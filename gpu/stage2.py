"""Stage 2, Qwen3-1.7B -> 14B: (1) ridge with 4/8/12 source layers, (2) rank-16 KL training on top (OneTriangle's recipe),
(3) SVD retry, only if transfer beats the 1.7B alone on ARC and RACE.

K is picked by KL on web validation docs, never on the benchmarks. python stage2.py [--tiny]
"""
import json, math, os, random, time
import numpy as np
import torch
import torch.nn.functional as Fn
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
import kv14b as b
from kv14b import TINY, DEV, F, H, D, LAM, log, ids, prefill, kvs, content, rope, step, greedy, found, Source, Map, build, compress, out_stats, read_metric

KS = (2, 3) if TINY else (4, 8, 12)
R, BS, LR = 16, 2 if TINY else 8, 2e-4
STEPS, BUDGET = (4, 60) if TINY else (400, 2700)        # stop at whichever comes first (seconds)
LEN = 96 if TINY else 1024
RES = {}
def save(): json.dump(RES, open("stage2_tiny.json" if TINY else "stage2.json", "w"))

def near(t, Ls, Lt):                                    # nearest first, so smaller K are leading sub-blocks
    c = round(t * (Ls - 1) / (Lt - 1)); return tuple(sorted(range(Ls), key=lambda s: (abs(s - c), s))[:max(KS)])

def fit(src, tgt, docs, Ls, Lt):
    n, XX, SX, XY, SY, YY = 0, {}, {}, {}, {}, {}
    add = lambda S, k, v: S.__setitem__(k, S[k].add_(v) if k in S else v.clone())
    for i, d in enumerate(docs):
        s, tc, done = src(d, Ls), prefill(tgt, d), set()
        for t in range(Lt):
            g, y = near(t, Ls, Lt), content(tc, t)
            for w in (0, 1):
                X, Y = s.x(("kv", g), w)[1:], y[w][1:]
                if (g, w) not in done: add(XX, (g, w), X.T @ X); add(SX, (g, w), X.sum(0)); done.add((g, w))
                add(XY, (t, w), X.T @ Y); add(SY, (t, w), Y.sum(0)); add(YY, (t, w), Y.square().sum())
        n += len(d) - 1
        if i % 50 == 0: log(f"calib {i}/{len(docs)}", f"{torch.cuda.max_memory_allocated()/1e9:.1f}GB peak" if DEV == "cuda" else "")
    W, scale = {K: {} for K in KS}, {}
    for g, w in list(XX):
        A, mu = XX.pop((g, w)).double() / n, SX[g, w].double() / n; A -= torch.outer(mu, mu); rx = (A.diagonal() + mu**2).mean().sqrt().item()
        for K in KS:
            f = K * F; AK = A[:f, :f].clone(); AK.diagonal().add_(LAM * AK.diagonal().mean()); ch = torch.linalg.cholesky(AK); del AK
            for t in [t for t in range(Lt) if near(t, Ls, Lt) == g]:
                my = SY[t, w].double() / n; Wt = torch.cholesky_solve(XY[t, w][:f].double() / n - torch.outer(mu[:f], my), ch)
                W[K][t, w] = (("kv", g[:K]), Wt.float(), None, (my - mu[:f] @ Wt).float())
                scale[t, w] = (rx, ((YY[t, w].double() / n / F) ** .5).item())
            del ch
    return W, scale

class Trained:
    """y = X W0 + b + ry * (X A / (rx sqrt(f))) B : frozen ridge plus a trained rank-R residual."""
    def __init__(self, base, scale):
        self.base, self.m, self.p, self.s = base, base.m, {}, scale; g = torch.Generator().manual_seed(0)
        for k, (_, W, _, _) in base.t.items():
            A = torch.randn(W.shape[0], R, generator=g).to(DEV) / (scale[k][0] * W.shape[0] ** .5)
            self.p[k] = (torch.nn.Parameter(A), torch.nn.Parameter(torch.zeros(R, F, device=DEV)))
    def params(self): return [x for p in self.p.values() for x in p]
    def __call__(self, s, l, w): g, W, _, c = self.base.t[l, w]; X = s.x(g, w); A, B = self.p[l, w]; return X @ W + c + self.s[l, w][1] * ((X @ A) @ B)
    def merged(self): return Map(self.m, {k: (g, (W + self.s[k][1] * (self.p[k][0] @ self.p[k][1])).detach(), None, c) for k, (g, W, _, c) in self.base.t.items()})

def kl(mp, src, tgt, d, s0, Ls, Lt):
    """KL(native target || target reading a translated prefix d[:s0]) over the continuation."""
    with torch.no_grad(): s, sink, ref = src(d[:s0], Ls), prefill(tgt, d[:1]), Fn.log_softmax(tgt(input_ids=ids(d[:-1]), use_cache=False).logits[0, s0:].float(), -1)
    lp = Fn.log_softmax(step(tgt, build(tgt, mp, s, s0, sink, Lt), d[s0:-1]), -1)
    return (ref.exp() * (ref - lp)).sum(-1).mean()

def train(base, scale, src, tgt, docs, val, Ls, Lt):
    mp, rng = Trained(base, scale), random.Random(0); opt = torch.optim.AdamW(mp.params(), lr=LR, weight_decay=0.0)
    def validate():
        with torch.no_grad(): return float(np.mean([kl(mp, src, tgt, d, int(LEN * .75), Ls, Lt).item() for d in val]))
    best, state, t0, hist = validate(), None, time.time(), []; log(f"train step 0 val KL {best:.4f}")
    stream = sum(docs, []); hist.append((0, best))
    for it in range(1, STEPS + 1):
        for x in opt.param_groups: x["lr"] = LR * min(1, it / 10) * 0.5 * (1 + math.cos(math.pi * min(1, it / STEPS)))
        tot = 0
        for _ in range(BS):                             # random prefix length, so it is not tied to one context size
            c = 16 if TINY else 192; s0 = rng.randrange(24, 64) if TINY else int(math.exp(rng.uniform(math.log(128), math.log(2048))))
            o = rng.randrange(len(stream) - s0 - c - 1)
            with torch.enable_grad(): loss = kl(mp, src, tgt, stream[o:o + s0 + c + 1], s0, Ls, Lt) / BS; loss.backward()
            tot += loss.item()
        assert math.isfinite(tot), "loss is not finite"
        torch.nn.utils.clip_grad_norm_(mp.params(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
        stop = it == STEPS or time.time() - t0 > BUDGET
        if it % 20 == 0 or stop or it == 5:
            v = validate(); hist.append((it, v)); log(f"train step {it} loss {tot:.4f} val KL {v:.4f} ({time.time()-t0:.0f}s)")
            if v < best: best, state = v, [x.detach().clone() for x in mp.params()]
        if stop: break
    if state:
        for x, y in zip(mp.params(), state): x.data.copy_(y)
    RES["train"] = hist; save(); return mp.merged()

def evaluate(maps, src, s_m, t_m, tok, held, Ls, Lt, tag, baselines=True):
    NAT, SML = "native 14B", "small 1.7B alone"; names = [NAT, SML, *maps]
    def caches(t):
        yield NAT, t_m, prefill(t_m, t)
        yield SML, s_m, prefill(s_m, t)
        s, sink = src(t, Ls), prefill(t_m, t[:1])
        for k, m in maps.items(): yield k, t_m, build(t_m, m, s, len(t), sink, Lt)
    letters, passed = torch.tensor([tok.encode(" " + x)[0] for x in "ABCDE"], device=DEV), {a: [] for a in maps}
    for name, exs in json.load(open("bench.json")).items():
        exs = exs[:2] if TINY else exs; ok = {a: [] for a in names}
        for i, x in enumerate(exs):
            if i % 100 == 0: log(f"scored {name} {i}/{len(exs)}")
            t = tok.encode(x["ctx"])
            for a, m, c in caches(t[:-1] if "endings" in x else t):
                if "endings" not in x: pred = int(step(m, c, tok.encode("Answer:"))[-1][letters[:x["n"]]].argmax())
                else:
                    sc = []
                    for e in x["endings"]:
                        e = tok.encode(" " + e); lp = Fn.log_softmax(step(m, c, t[-1:] + e[:-1]), -1); sc.append(float(lp[torch.arange(len(e)), torch.tensor(e)].mean())); c.crop(-len(e))
                    pred = int(np.argmax(sc))
                ok[a].append(int(pred == x["gold"]))
        nat, sml = np.array(ok[NAT], float), np.array(ok[SML], float)
        for a, v in ok.items():
            v = np.array(v, float); ds = v - sml; ci = 1.96 * ds.std(ddof=1) / len(v) ** .5; dn = v - nat
            log(f"  {name} {a:26s} acc {100*v.mean():5.1f}  vs 14B {100*dn.mean():+5.1f}  vs 1.7B {100*ds.mean():+5.1f} +- {100*ci:.1f}")
            if a in maps and name != "HellaSwag": passed[a].append(ds.mean() - ci > 0)
        RES[f"{tag}|acc|{name}"] = ok; save()
    rng, hs = random.Random(3), sum(held, []); PL = ["Lisbon", "Oslo", "Denver", "Cairo", "Madrid", "Boston", "Dublin", "Tokyo"]
    WD = "apple river silver garden window orange tiger coffee winter mountain piano bridge forest candle rocket butter".split()
    for n in ((128,) if TINY else (1024, 4096, 8192)):
        hit = {a: {"codes": [], "words": []} for a in names}
        for _ in range(1 if TINY else 50):
            for kind in ("codes", "words"):
                ans = "".join(rng.choices("0123456789", k=5)) if kind == "codes" else rng.choice(WD); stem = f" The secret {kind[:-1]} for the {rng.choice(PL)} office is"
                o, at = rng.randrange(len(hs) - n), rng.randrange(20 if TINY else 50, int(n * .7 if TINY else n * .9)); d = hs[o:o + n]
                t = (d[:at] + tok.encode(f"{stem} {ans}.") + d[at:])[:n]; q = tok.encode("\n\nReminder:" + stem)
                for a, m, c in caches(t): hit[a][kind].append(int(found(ans, tok.decode(greedy(m, c, q, 12)))))
        for a in names: log(f"  recall@{n} {a:26s} codes {np.mean(hit[a]['codes']):.2f} words {np.mean(hit[a]['words']):.2f}")
        RES[f"{tag}|recall|{n}"] = hit; save()
    return {a: len(p) > 0 and all(p) for a, p in passed.items()}

def ttft(maps, src, t_m, stream, Ls, Lt):
    for n in ((64,) if TINY else (1024, 4096, 8192, 16384, 32768)):
        T = {}
        try:
            for rep in range(2 if TINY else 5):
                d = stream[rep * 100: rep * 100 + n]
                for a in ["native 14B", *maps]:
                    b.sync(); t = time.perf_counter()
                    c = prefill(t_m, d[:-1]) if a == "native 14B" else build(t_m, maps[a], src(d[:-1], Ls, keep=False), n - 1, prefill(t_m, d[:1]), Lt)
                    step(t_m, c, d[-1:]); b.sync(); T.setdefault(a, []).append(time.perf_counter() - t); del c
        except torch.OutOfMemoryError: log(f"  {n} tokens: out of GPU memory, skipped"); torch.cuda.empty_cache(); continue
        med = {k: float(np.median(v[1:])) for k, v in T.items()}; RES[f"ttft|{n}"] = T; save()
        for k, v in med.items(): log(f"  {n:6d} {k:26s} {v*1e3:9.1f} ms {med['native 14B']/v:5.2f}x")

def main():
    if TINY:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B"); torch.manual_seed(0)
        mk = lambda L_, h, dim: Qwen3ForCausalLM(Qwen3Config(vocab_size=152000, hidden_size=dim, intermediate_size=64, num_hidden_layers=L_, num_attention_heads=h, num_key_value_heads=8, head_dim=128, rope_theta=b.THETA)).eval()
        s_m, t_m = mk(4, 16, 256), mk(5, 40, 256)
    else:
        tok = AutoTokenizer.from_pretrained(b.TGT); ld = lambda n: AutoModelForCausalLM.from_pretrained(n, dtype=torch.bfloat16, device_map=DEV, attn_implementation="sdpa").eval(); s_m, t_m = ld(b.SRC), ld(b.TGT)
    for m in (s_m, t_m): m.requires_grad_(False)
    src, Ls, Lt = Source(s_m), len(s_m.model.layers), len(t_m.model.layers)
    docs = [d for d in (tok.encode(x)[:LEN] for x in json.load(open("docs3k.json"))) if len(d) == LEN]; log("docs", len(docs))
    # same split as stage 1: [0:500] ridge fit, [500:1000] held out; training uses only later docs
    cal, held, val, tr = (docs[:6], docs[6:12], docs[12:14], docs[14:60]) if TINY else (docs[:500], docs[500:1000], docs[1010:1034], docs[1040:])
    if os.path.exists("s2maps.pt") and not TINY: W, scale = torch.load("s2maps.pt", map_location=DEV)
    else:
        W, scale = fit(src, t_m, cal, Ls, Lt)
        if not TINY: torch.save((W, scale), "s2maps.pt")
    if DEV == "cuda": torch.cuda.empty_cache()
    ridge = {K: Map(Ls, W[K]) for K in KS}
    v = {K: float(np.mean([kl(ridge[K], src, t_m, d, int(LEN * .75), Ls, Lt).item() for d in val])) for K in KS}; K = min(v, key=v.get); log("STEP 1: web validation KL by source layers", {k: round(x, 4) for k, x in v.items()}, "-> K =", K); RES["val_kl"] = v
    log("STEP 2: KL training"); trained = train(ridge[K], scale, src, t_m, tr, val, Ls, Lt)
    if not TINY: torch.save({k: (x[0], x[1], x[3]) for k, x in trained.t.items()}, "trained.pt")
    maps = {f"ridge K={k}": m for k, m in ridge.items()} | {f"K={K} + KL training": trained}
    passed = evaluate(maps, src, s_m, t_m, tok, held, Ls, Lt, "main"); log("beats the 1.7B alone on ARC and RACE:", passed)
    key = f"K={K} + KL training"; stream = sum(docs[:200], [])
    if passed[key] or TINY:
        log("STEP 3: pass mark met, retrying SVD"); st, met = out_stats(trained, src, cal[:2 if TINY else 40], Lt), read_metric(t_m, cal[:2 if TINY else 10])
        sv = {f"trained + SVD {r}": compress(trained, st, (r, r), met) for r in (256, 512)}
        log("STEP 3 pass:", evaluate(sv, src, s_m, t_m, tok, held, Ls, Lt, "svd"))
    else: log("STEP 3: pass mark NOT met, SVD and layer skipping not retried"); sv = {}
    log("TTFT"); ttft({key: trained, **sv}, src, t_m, stream, Ls, Lt); log("ALL DONE")

if __name__ == "__main__": main()
