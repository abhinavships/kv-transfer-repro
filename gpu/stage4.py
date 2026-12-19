"""Stage 4: make the trained 1.7B -> 14B map fast. Rank-r factors (compress_local.py), bf16 mapping, KL retraining of the factors.

Targets fixed before the run: >= 2x TTFT at 8K, >= 80% on RACE (passage transferred), >= 80% of codes at 8K.
QuALITY is a second benchmark that did not shape any of the choices.
"""
import ast, json, math, os, random, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import kv14b as b, stage2 as s2
from kv14b import TINY, DEV, F, log, prefill, step, greedy, found, Source, content, kvs, flat

TRAIN_S, STEPS, LR, BS = (40, 4, 1e-4, 2) if TINY else (1320, 400, 1e-4, 8)
RES, OUT, T0 = {}, "stage4_tiny.json" if TINY else "stage4.json", time.time()
def save(): json.dump(RES, open(OUT, "w"))

_rope = {}
def rope(x, inverse=False):                             # cached tables; same maths as kv14b.rope from position 0
    T, key = x.shape[-2], x.shape[-1]
    if key not in _rope or _rope[key][0].shape[0] < T:
        a = torch.arange(max(T, 2048), device=x.device)[:, None].float() * b.THETA ** (-torch.arange(0, b.D, 2, device=x.device).float() / b.D); a = torch.cat([a, a], -1); _rope[key] = (a.cos(), a.sin())
    c, s = _rope[key][0][:T], _rope[key][1][:T]; s = -s if inverse else s; h1, h2 = x.chunk(2, -1); return x * c + torch.cat([-h2, h1], -1) * s
b.rope = lambda x, start=0, inverse=False, pos=None, _o=b.rope: rope(x, inverse) if pos is None and start == 0 else _o(x, start, inverse, pos)

class LowRank:
    """y = ((X A) + b_in) B + b, matmuls in bf16 (what is served is what is evaluated and trained)."""
    def __init__(self, fac, r, dtype=torch.bfloat16):
        self.m, self.dt, self.t, self.p = None, dtype, {}, {}
        for k, o in fac.items():
            (A, sa), (B, sb) = o["A"], o["B"]; ua, ub = 1 / (o["rx"] * A.shape[0] ** .5), o["ry"]     # unit-scale parameters, so one lr fits all
            self.p[k] = [(A[:, :r].to(DEV).float() * sa / ua), (B[:r].to(DEV).float() * sb / ub), o["b_in"][:r].to(DEV).float().clone(), o["b"].to(DEV).float().clone() / ub]
            self.t[k] = (tuple(o["g"][1]), ua, ub)
        self.ready = None
    def params(self): return [x for p in self.p.values() for x in p]
    def freeze(self): self.ready = {k: ((p[0] * self.t[k][1]).to(self.dt), (p[1] * self.t[k][2]).to(self.dt), p[2].to(self.dt), p[3] * self.t[k][2]) for k, p in self.p.items()}; return self
    def numel(self): return sum(p[0].numel() + p[1].numel() for p in self.p.values())
    def __call__(self, s, l, w):
        g, ua, ub = self.t[l, w]
        if not hasattr(s, "_b"): s._b = {}
        for i in g:
            if i not in s._b: s._b[i] = tuple(x.to(self.dt) for x in content(s.c, i))
        X = torch.cat([s._b[i][w] for i in g], 1)
        if self.ready: A, B, bi, bo = self.ready[l, w]
        else: p = self.p[l, w]; A, B, bi, bo = (p[0] * ua).to(self.dt), (p[1] * ub).to(self.dt), p[2].to(self.dt), p[3] * ub
        return (X @ A + bi) @ B + bo

def train(mp, src, tgt, docs, val, Ls, Lt):
    ps = [x.requires_grad_(True) for x in mp.params()]; mp.ready = None; opt = torch.optim.AdamW(ps, lr=LR, weight_decay=0.0); rng, t0, scale = random.Random(1), time.time(), 1.0
    stream = sum(docs, []); cut = int(s2.LEN * .75)
    def validate():
        with torch.no_grad(): return float(np.mean([s2.kl(mp, src, tgt, d, cut, Ls, Lt).item() for d in val]))
    best = validate(); state = [x.detach().cpu().clone() for x in ps]; hist = [(0, best)]; log(f"train step 0 val KL {best:.4f}")
    for it in range(1, STEPS + 1):
        frac = min(1, (time.time() - t0) / TRAIN_S)
        for x in opt.param_groups: x["lr"] = scale * LR * min(1, it / 10) * 0.5 * (1 + math.cos(math.pi * frac))
        tot = 0
        for _ in range(BS):
            c = 16 if TINY else 192; s0 = rng.randrange(24, 64) if TINY else int(math.exp(rng.uniform(math.log(128), math.log(6144)))); o = rng.randrange(len(stream) - s0 - c - 1)
            with torch.enable_grad(): loss = s2.kl(mp, src, tgt, stream[o:o + s0 + c + 1], s0, Ls, Lt) / BS; loss.backward()
            tot += loss.item()
        assert math.isfinite(tot); torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step(); opt.zero_grad(set_to_none=True); stop = frac >= 1 or it == STEPS
        if it % 20 == 0 or stop or it == 5:
            v = validate(); hist.append((it, v)); log(f"train step {it} loss {tot:.4f} val KL {v:.4f} lr x{scale:.2f} ({time.time()-t0:.0f}s)")
            if v < best: best, state = v, [x.detach().cpu().clone() for x in ps]
            elif v > 1.1 * best:                        # diverging: back to the best point with a third of the rate
                scale *= .3; opt.state.clear()
                for x, y in zip(ps, state): x.data.copy_(y)
                log("  diverged, restored best point, lr cut")
        if stop: break
    for x, y in zip(ps, state): x.data.copy_(y); x.requires_grad_(False)
    RES["train"] = hist; save(); return mp.freeze()

def main():
    if TINY:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B"); torch.manual_seed(0); mk = lambda L_, h: Qwen3ForCausalLM(Qwen3Config(vocab_size=152000, hidden_size=256, intermediate_size=64, num_hidden_layers=L_, num_attention_heads=h, num_key_value_heads=8, head_dim=128, rope_theta=b.THETA)).eval()
        s_m, t_m = mk(4, 16), mk(5, 40); fac = {(t, w): dict(g=("kv", (0, 1)), A=(torch.randn(2048, 64), .02), B=(torch.randn(64, 1024), .05), b=torch.zeros(1024), b_in=torch.zeros(64), rx=1.0, ry=1.0) for t in range(5) for w in (0, 1)}; ranks = (64, 32)
    else:
        tok = AutoTokenizer.from_pretrained(b.TGT); ld = lambda n: AutoModelForCausalLM.from_pretrained(n, dtype=torch.bfloat16, device_map=DEV, attn_implementation="sdpa").eval(); s_m, t_m = ld(b.SRC), ld(b.TGT); fac = torch.load("factors_r512.pt", map_location="cpu"); ranks = (512, 256)
    for m in (s_m, t_m): m.requires_grad_(False)
    src, Ls, Lt = Source(s_m), len(s_m.model.layers), len(t_m.model.layers); NAT, SML, CTL = "native 14B", "small 1.7B alone", "14B, no passage"
    docs = [d for d in (tok.encode(x)[:s2.LEN] for x in json.load(open("docs3k.json"))) if len(d) == s2.LEN]; held, val, tr = (docs[6:12], docs[12:14], docs[14:60]) if TINY else (docs[500:1000], docs[1010:1034], docs[1040:])
    log("loaded", torch.cuda.get_device_name() if DEV == "cuda" else "cpu")
    x = torch.randn(1, 8, 50, 128, device=DEV); assert (rope(rope(x), True) - x).abs().max() < 1e-3
    vkl = lambda mp: float(np.mean([s2.kl(mp, src, t_m, d, int(s2.LEN * .75), Ls, Lt).item() for d in val]))
    if not TINY:
        RES["val"] = {}
        for r in (512, 384, 256, 128):
            for nm, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)): mp = LowRank(fac, r, dt).freeze(); mp.p = {}; RES["val"][f"{r} {nm}"] = vkl(mp); log(f"val KL rank {r} {nm}: {RES['val'][f'{r} {nm}']:.4f}")
        save()
    hi, lo = ranks; maps = {f"SVD {hi}": LowRank(fac, hi).freeze(), f"SVD {lo}": LowRank(fac, lo).freeze()}; stream = sum(docs[:200], [])

    def ttft(arms, ns, tag):
        for n in ns:
            T = {}
            try:
                for rep in range(2 if TINY else 8):
                    d = stream[rep * 100: rep * 100 + n]
                    for a in [NAT, *arms]:
                        b.sync(); t = time.perf_counter()
                        if a == NAT: c = prefill(t_m, d[:-1])
                        else: c = b.build(t_m, arms[a], src(d[:-1], Ls, keep=False), n - 1, prefill(t_m, d[:1]), Lt)
                        step(t_m, c, d[-1:]); b.sync(); T.setdefault(a, []).append(time.perf_counter() - t); del c
                    b.sync(); t = time.perf_counter(); src(d[:-1], Ls, keep=False); b.sync(); T.setdefault("(1.7B prefill only)", []).append(time.perf_counter() - t)
            except torch.OutOfMemoryError: log(f"  {n}: out of memory, skipped"); torch.cuda.empty_cache(); continue
            RES[f"{tag}|{n}"] = T; save(); med = {k: float(np.median(v[1:])) for k, v in T.items()}
            for k, v in med.items(): log(f"  TTFT {n:6d} {k:22s} {v*1e3:9.1f} ms {med[NAT]/v:5.2f}x")
    log("PART 1: TTFT"); ttft(maps, (64,) if TINY else (1024, 8192, 32768), "ttft")

    log("PART 2: retrain rank", hi); tr_map = train(LowRank(fac, hi), src, t_m, tr, val, Ls, Lt); maps[f"SVD {hi} + retrain"] = tr_map
    if not TINY: torch.save({k: ((p[0] * tr_map.t[k][1]).half().cpu(), (p[1] * tr_map.t[k][2]).half().cpu(), p[2].cpu(), (p[3] * tr_map.t[k][2]).cpu(), tr_map.t[k][0]) for k, p in tr_map.p.items()}, "fast_r512.pt")
    letters = torch.tensor([tok.encode(" " + x)[0] for x in "ABCDE"], device=DEV)
    def caches(p):
        s, sink = src(p, Ls, keep=False), prefill(t_m, p[:1])
        return {NAT: (t_m, prefill(t_m, p)), SML: (s_m, prefill(s_m, p)), CTL: (t_m, None), **{k: (t_m, b.build(t_m, m, s, len(p), sink, Lt)) for k, m in maps.items()}}
    race = [(x["ctx"][:x["ctx"].rindex("Question: ")], x["ctx"][x["ctx"].rindex("Question: "):], x["n"], x["gold"]) for x in json.load(open("bench.json"))["RACE-high"]]
    qual = [("Passage: " + x["article"] + "\n\n", f"Question: {x['question']}\n" + "".join(f"{'ABCD'[i]}. {o}\n" for i, o in enumerate(ast.literal_eval(x["options"]) if isinstance(x["options"], str) else x["options"])), 4, int(x["answer"])) for x in json.load(open("quality.json"))]
    for name, exs in (("RACE", race), ("QuALITY", qual)):
        exs = exs[:3] if TINY else exs; ok, grp, last = {}, [], None
        for i, (p, q, n, gold) in enumerate(exs):
            if i % 60 == 0: log(f"scored {name} {i}/{len(exs)}")
            if p != last: C = None; C, last = caches(tok.encode(p)[:600] if TINY else tok.encode(p)), p
            grp.append(hash(p)); t = tok.encode(q + "Answer:")
            for a, (m, c) in C.items():
                ok.setdefault(a, []).append(int(int(step(m, c, t)[-1][letters[:n]].argmax()) == gold))
                if c is not None: c.crop(-len(t))
        C = None; g = np.unique(grp, return_inverse=True)[1]
        def ci(d):                                      # article-clustered 95% interval
            e = np.bincount(g, d - d.mean()); G = len(e); return f"{100*d.mean():+5.1f} +- {196*(G/max(G-1,1)*(e**2).sum())**.5/len(d):.1f}"
        A = {a: np.array(v, float) for a, v in ok.items()}; RES[name], RES[name + "|group"] = ok, g.tolist(); save()
        for a, v in A.items(): log(f"  {name} {a:22s} acc {100*v.mean():5.1f}  vs 1.7B {ci(v-A[SML])}  vs 14B {ci(v-A[NAT])}  vs no passage {ci(v-A[CTL])}  (n={len(v)}, passages={g.max()+1})")
    log("PART 4: recall"); rng, hs = random.Random(7), sum(held, [])
    for n in ((128,) if TINY else (8192, 16384)):
        hit = {a: [] for a in (NAT, *maps)}
        for _ in range(1 if TINY else 50):
            ans = "".join(rng.choices("0123456789", k=5)); stem = f" The secret code for the {rng.choice(['Lisbon', 'Oslo', 'Denver', 'Cairo', 'Madrid', 'Boston'])} office is"; o, at = rng.randrange(len(hs) - n), rng.randrange(20 if TINY else 50, int(n * .7 if TINY else n * .9)); d = hs[o:o + n]
            t = (d[:at] + tok.encode(f"{stem} {ans}.") + d[at:])[:n]; q = tok.encode("\n\nReminder:" + stem); s, sink = src(t, Ls, keep=False), prefill(t_m, t[:1])
            for a in hit: hit[a].append(int(found(ans, tok.decode(greedy(t_m, prefill(t_m, t) if a == NAT else b.build(t_m, maps[a], s, n, sink, Lt), q, 12)))))
        for a, v in hit.items(): log(f"  recall@{n} {a:22s} codes {np.mean(v):.2f}")
        RES[f"recall|{n}"] = hit; save()
    log("PART 5: TTFT, final map"); ttft({f"SVD {hi} + retrain": tr_map, f"SVD {lo}": maps[f"SVD {lo}"]}, (64,) if TINY else (1024, 2048, 4096, 8192, 16384, 32768), "ttft_final"); log(f"ALL DONE in {(time.time()-T0)/60:.0f} min")

if __name__ == "__main__": main()
