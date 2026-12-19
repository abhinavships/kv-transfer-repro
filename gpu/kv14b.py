"""Qwen3-1.7B -> Qwen3-14B KV transfer on one GPU (PyTorch port of kvmap.py / early_exit.py / bench.py).

Settings were chosen on Qwen3-0.6B -> 1.7B, so this pair is a held-out check of them.
python kv14b.py [--tiny]   (--tiny: random 2-minute CPU smoke test, no downloads)
"""
import json, os, random, re, sys, time
import numpy as np
import torch
import torch.nn.functional as Fn
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

TINY = "--tiny" in sys.argv
SRC, TGT = "Qwen/Qwen3-1.7B", "Qwen/Qwen3-14B"
H, D, THETA, K, LAM = 8, 128, 1e6, 4, 1e-3
F = H * D
DEV = "cpu" if TINY else "cuda"
N_CAL, N_STAT, N_MET, CAL_LEN, P, C = (6, 2, 2, 96, 64, 32) if TINY else (500, 40, 10, 1024, 768, 256)
OUT = "results_tiny.json" if TINY else "results.json"
RES = {}
torch.set_grad_enabled(False)
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def save(): json.dump(RES, open(OUT, "w"))
def sync():
    if DEV == "cuda": torch.cuda.synchronize()

def rope(x, start=0, inverse=False, pos=None):          # HF convention (rotate_half); x [..., T, D]
    pos = torch.arange(start, start + x.shape[-2], device=x.device) if pos is None else pos
    f = THETA ** (-torch.arange(0, D, 2, device=x.device).float() / D)
    a = pos[:, None].float() * f; c, s = torch.cat([a, a], -1).cos(), torch.cat([a, a], -1).sin() * (-1 if inverse else 1)
    h1, h2 = x.chunk(2, -1); return x * c + torch.cat([-h2, h1], -1) * s

def ids(t): return torch.tensor(t, device=DEV)[None]
def prefill(model, toks):
    c = DynamicCache(); model.model(input_ids=ids(toks), past_key_values=c, use_cache=True); return c
def kvs(c, l): return c.layers[l].keys, c.layers[l].values
def flat(a): return a[0].transpose(0, 1).reshape(a.shape[2], F)
def content(c, l):                                      # RoPE-free K and V, [T, F] fp32
    k, v = kvs(c, l); return flat(rope(k.float(), inverse=True)), flat(v.float())

class Source:
    """Runs the first m source layers; keeps KV and hidden states."""
    def __init__(self, model):
        self.model, self.layers, self.n, self.hs = model, model.model.layers, len(model.model.layers), []
        model.model.embed_tokens.register_forward_hook(lambda m, i, o: self.hs.append(o))
        for x in self.layers: x.register_forward_hook(lambda m, i, o: self.hs.append(o[0] if isinstance(o, tuple) else o))
    def __call__(self, toks, m, keep=True):
        self.hs.clear(); self.model.model.layers = self.layers[:m]; self.model.config.num_hidden_layers = m
        try: c = prefill(self.model, toks)
        finally: self.model.model.layers = self.layers; self.model.config.num_hidden_layers = self.n
        s = State(c, list(self.hs) if keep else []); self.hs.clear(); return s

class State:
    def __init__(self, cache, hs): self.c, self.hs, self._kv, self._h = cache, hs, {}, {}
    def kv(self, l):
        if l not in self._kv: self._kv[l] = content(self.c, l)
        return self._kv[l]
    def x(self, group, w):                              # group: ("kv", layers) or ("hid", depths)
        if group[0] == "kv": return torch.cat([self.kv(l)[w] for l in group[1]], 1)
        if group not in self._h:
            xs = [self.hs[i][0].float() for i in group[1]]
            self._h[group] = torch.cat([x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt() for x in xs], 1)
        return self._h[group]

def group(t, m, Ls, Lt):
    c = t * (Ls - 1) / (Lt - 1); near = tuple(sorted(range(Ls), key=lambda s: (abs(s - c), s))[:K])
    return ("kv", near) if max(near) < m else ("hid", (0, m // 2, m - 3, m))

def accumulate(src, tgt, docs, exits, Ls, Lt):
    n, XX, SX, XY, SY = 0, {}, {}, {}, {}
    def add(S, k, v): S[k] = S[k] + v if k in S else v.clone()
    need = {(group(t, m, Ls, Lt), t) for m in exits for t in range(Lt)}
    for i, d in enumerate(docs):
        s, tc = src(d, Ls), prefill(tgt, d); Y = [content(tc, t) for t in range(Lt)]
        done = set()
        for g, t in need:
            for w in (0, 1):
                gk = (g, w if g[0] == "kv" else 0); X = s.x(g, w)[1:]          # position 0 is the attention sink: always native
                if gk not in done: add(XX, gk, X.T @ X); add(SX, gk, X.sum(0)); done.add(gk)
                add(XY, (g, t, w), X.T @ Y[t][w][1:])
        for t in range(Lt):
            for w in (0, 1): add(SY, (t, w), Y[t][w][1:].sum(0))
        n += len(d) - 1
        if i % 50 == 0: log(f"calib {i}/{len(docs)}", f"{torch.cuda.memory_allocated()/1e9:.1f}GB" if DEV == "cuda" else "")
    W = {}
    for gk in list(XX):
        g, gw = gk; A, mu = XX.pop(gk).double() / n, SX[gk].double() / n; A -= torch.outer(mu, mu)
        A += LAM * A.diagonal().mean() * torch.eye(len(A), device=DEV, dtype=torch.float64); ch = torch.linalg.cholesky(A); del A
        for k in [k for k in XY if k[0] == g and (g[0] == "hid" or k[2] == gw)]:
            my = SY[k[1], k[2]].double() / n; w_ = torch.cholesky_solve(XY.pop(k).double() / n - torch.outer(mu, my), ch)
            W[k] = (w_.float(), (my - mu @ w_).float())
    return W

class Map:
    def __init__(self, m, t): self.m, self.t = m, t     # t[(l, w)] = (group, A, B|None, b)
    def __call__(self, s, l, w):
        g, A, B, b = self.t[l, w]; y = s.x(g, w) @ A; return (y if B is None else y @ B) + b
    def params(self): return sum(A.numel() + (0 if B is None else B.numel()) for _, A, B, _ in self.t.values())

def out_stats(mp, src, docs, Lt):
    mu, S, n = {}, {}, 0
    for d in docs:
        s = src(d, mp.m)
        for k in mp.t:
            y = mp(s, *k)[1:].double(); mu[k] = mu.get(k, 0) + y.sum(0); S[k] = S.get(k, 0) + y.T @ y
        n += len(d) - 1
    return {k: (mu[k] / n, S[k] / n - torch.outer(mu[k] / n, mu[k] / n)) for k in S}

def read_metric(tgt, docs):
    """K: second moment of the target's queries after a random relative rotation. V: W_o^T W_o. Block-diagonal per KV head."""
    Q, hooks, gen = {}, [], torch.Generator().manual_seed(0)
    def mk(l):
        def f(m, i, o):                                 # [1, T, heads, D]
            q = o[0].transpose(0, 1).float()
            for _ in range(4):
                r = rope(q, pos=torch.randint(1, P, (q.shape[1],), generator=gen).to(DEV)).reshape(H, -1, D); Q[l] = Q.get(l, 0) + (r.transpose(1, 2) @ r).double()
        return f
    for l, x in enumerate(tgt.model.layers): hooks.append(x.self_attn.q_norm.register_forward_hook(mk(l)))
    for d in docs: prefill(tgt, d)
    for h in hooks: h.remove()
    M = {}
    for l, x in enumerate(tgt.model.layers):
        Wo = x.self_attn.o_proj.weight.double(); Wo = Wo.reshape(Wo.shape[0], H, -1, D)
        M[l, 0], M[l, 1] = torch.block_diag(*Q[l]), torch.block_diag(*torch.einsum("ohgi,ohgj->hij", Wo, Wo))
    return M

def compress(mp, st, rank, metric=None, plain=False):
    out = {}; I = torch.eye(F, device=DEV, dtype=torch.float64)
    for k, (g, A, _, b) in mp.t.items():
        r = rank[k[1]]; W, (mu, S), b = A.double(), st[k], b.double()
        if plain:
            U, s, Vt = torch.linalg.svd(W, full_matrices=False); out[k] = (g, (U[:, :r] * s[:r]).float(), Vt[:r].float(), b.float()); continue
        N = Ni = I
        if metric is not None:
            e, U = torch.linalg.eigh(metric[k] + 0.02 * metric[k].diagonal().mean() * I); N, Ni = (U * e.sqrt()) @ U.T, (U / e.sqrt()) @ U.T
        E = torch.linalg.eigh(N @ S @ N)[1].flip(1)[:, :r]; B = E.T @ Ni
        out[k] = (g, (W @ N @ E).float(), B.float(), (mu + (b - mu) @ N @ E @ B).float())
    return Map(mp.m, out)

def build(tgt, mp, s, n, sink, Lt):
    c = DynamicCache()
    for l in range(Lt):
        k, v = (mp(s, l, w)[:n].reshape(1, n, H, D).transpose(1, 2) for w in (0, 1)); sk, sv = kvs(sink, l)
        c.update(torch.cat([sk[:, :, :1], rope(k).to(sk.dtype)[:, :, 1:]], 2), torch.cat([sv[:, :, :1], v.to(sv.dtype)[:, :, 1:]], 2), l)
    return c

def step(model, cache, toks): return model(input_ids=ids(toks), past_key_values=cache, use_cache=True).logits[0].float()
def greedy(model, cache, toks, n):
    out = []
    for _ in range(n): toks = [int(step(model, cache, toks)[-1].argmax())]; out += toks
    return out
def found(ans, text): return re.search(rf"(?<!\w){ans}(?!\w)", text, re.I) is not None

def main():
    if TINY:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
        mk = lambda L_, h, dim: Qwen3ForCausalLM(Qwen3Config(vocab_size=152000, hidden_size=dim, intermediate_size=64, num_hidden_layers=L_, num_attention_heads=h, num_key_value_heads=8, head_dim=128, rope_theta=THETA)).eval()
        torch.manual_seed(0); s_m, t_m = mk(8, 16, 1024), mk(10, 40, 256); exits = (8, 6)
    else:
        tok = AutoTokenizer.from_pretrained(TGT); load = lambda n: AutoModelForCausalLM.from_pretrained(n, dtype=torch.bfloat16, device_map=DEV, attn_implementation="sdpa").eval()
        s_m, t_m = load(SRC), load(TGT); exits = (28, 21)
    for m in (s_m, t_m): assert (m.config.num_key_value_heads, m.config.head_dim) == (H, D)
    src, Ls, Lt = Source(s_m), len(s_m.model.layers), len(t_m.model.layers); FULL, EX = exits
    log("loaded", Ls, Lt, torch.cuda.get_device_name() if DEV == "cuda" else "cpu")
    docs = [d for d in (tok.encode(x)[:CAL_LEN] for x in json.load(open("docs.json"))) if len(d) == CAL_LEN]
    cal, held = docs[:N_CAL], docs[N_CAL:]; log("docs", len(docs)); assert len(held) >= (4 if TINY else 60)

    # self-checks: our RoPE inverts HF's, and an identity map reproduces native logits
    c = prefill(t_m, held[0][:P]); ref = step(t_m, prefill(t_m, held[0][:P]), held[0][P:P + 8])
    rt = DynamicCache()
    for l in range(Lt):
        k, v = kvs(c, l); rt.update(rope(rope(k.float(), inverse=True)).to(k.dtype), v, l)
    e = (step(t_m, rt, held[0][P:P + 8]) - ref).abs().max().item(); log("round-trip max logit error", e); assert e < 1.0
    assert (rope(flat(kvs(c, 1)[0].float()).reshape(1, P, H, D).transpose(1, 2), 0, True) ** 2).sum() > 0
    k0 = t_m.model.layers[0].self_attn; h0 = t_m.model.layers[0].input_layernorm(t_m.model.embed_tokens(ids(held[0][:P])))
    raw = k0.k_norm(k0.k_proj(h0).view(1, P, H, D)).float().reshape(P, F); e = (raw - content(c, 0)[0]).abs().max().item(); log("strip-RoPE error vs raw keys", e); assert e < 0.2 * raw.abs().max().item()

    t0 = time.time()
    if os.path.exists("maps.pt") and not TINY: W = torch.load("maps.pt", map_location=DEV)
    else:
        W = accumulate(src, t_m, cal, exits, Ls, Lt)
        if not TINY: torch.save(W, "maps.pt")
    log(f"fit {time.time()-t0:.0f}s")
    mk = lambda m: Map(m, {(t, w): (group(t, m, Ls, Lt), W[group(t, m, Ls, Lt), t, w][0], None, W[group(t, m, Ls, Lt), t, w][1]) for t in range(Lt) for w in (0, 1)})
    full, ex = mk(FULL), mk(EX); met = read_metric(t_m, cal[:N_MET]); sf, se = (out_stats(m, src, cal[:N_STAT], Lt) for m in (full, ex))
    maps = {"full map": full, "plain SVD 256": compress(full, sf, (256, 256), plain=True), "data SVD 256": compress(full, sf, (256, 256)),
            "query SVD 256": compress(full, sf, (256, 256), met), "query SVD 512": compress(full, sf, (512, 512), met),
            f"{EX}/{FULL} layers": ex, f"{EX}/{FULL} + query SVD 512": compress(ex, se, (512, 512), met), f"{EX}/{FULL} + query SVD K512/V256": compress(ex, se, (512, 256), met)}
    del sf, se, met; RES["params"] = {k: m.params() for k, m in maps.items()}; log("params M", {k: round(v / 1e6) for k, v in RES["params"].items()})
    NAT, SML = "native 14B", "small 1.7B alone"; names = [NAT, SML, *maps]

    def caches(t):                                      # yields (arm, model, cache); the source runs once per prompt
        yield NAT, t_m, prefill(t_m, t)
        yield SML, s_m, prefill(s_m, t)
        s, sink = src(t, Ls), prefill(t_m, t[:1])
        for k, m in maps.items(): yield k, t_m, build(t_m, m, s, len(t), sink, Lt)

    log("PART 1: TTFT"); stream = sum(docs, [])
    def ttft(n, T):
        for rep in range(2 if TINY else 6):
            d = stream[rep * 100: rep * 100 + n]
            for a in [NAT, *maps]:
                sync(); t = time.perf_counter()
                if a == NAT: c = prefill(t_m, d[:-1])
                else: c = build(t_m, maps[a], src(d[:-1], maps[a].m, keep=maps[a].m < Ls), n - 1, prefill(t_m, d[:1]), Lt)
                step(t_m, c, d[-1:]); sync(); T.setdefault(a, []).append(time.perf_counter() - t); del c
            sync(); t = time.perf_counter(); src(d[:-1], Ls); sync(); T.setdefault("(source prefill only)", []).append(time.perf_counter() - t)
    for n in ((64,) if TINY else (1024, 2048, 4096, 8192, 16384, 32768)):
        T = {}
        try: ttft(n, T)
        except torch.OutOfMemoryError: log(f'  {n} tokens: out of GPU memory, skipped'); torch.cuda.empty_cache(); continue
        med = {k: float(np.median(v[1:])) for k, v in T.items()}; RES[f"ttft|{n}"] = T
        for k, v in med.items(): log(f"  {n:6d} {k:30s} {v*1e3:9.1f} ms {med[NAT]/v:6.2f}x")
        save()

    log("PART 2: KL on held-out web text"); R = {a: [] for a in names}
    for d in held[:2 if TINY else 60]:
        ref = None
        for a, m, c in caches(d[:P]):
            lp = Fn.log_softmax(step(m, c, d[P:-1]), -1); ref = lp if a == NAT else ref; R[a].append(float((ref.exp() * (ref - lp)).sum(-1).mean()))
    for a, v in R.items(): log(f"  {a:30s} KL {np.mean(v):.3f} +- {1.96*np.std(v, ddof=1)/len(v)**.5:.3f}")
    RES["kl"] = R; save()

    log("PART 3: accuracy"); letters = torch.tensor([tok.encode(" " + x)[0] for x in "ABCDE"], device=DEV)
    for name, exs in json.load(open("bench.json")).items():
        exs = exs[:2] if TINY else exs; ok = {a: [] for a in names}
        for i, x in enumerate(exs):
            if i % 50 == 0: log(f"scored {name} {i}/{len(exs)}")
            t = tok.encode(x["ctx"])
            for a, m, c in caches(t[:-1] if "endings" in x else t):
                if "endings" not in x: pred = int(step(m, c, tok.encode("Answer:"))[-1][letters[:x["n"]]].argmax())
                else:
                    sc = []
                    for e in x["endings"]:
                        e = tok.encode(" " + e); lp = Fn.log_softmax(step(m, c, t[-1:] + e[:-1]), -1); sc.append(float(lp[torch.arange(len(e)), torch.tensor(e)].mean())); c.crop(-len(e))
                    pred = int(np.argmax(sc))
                ok[a].append(int(pred == x["gold"]))
        nat, sml = np.array(ok[NAT], float), np.array(ok[SML], float); ci = lambda d: f"{100*d.mean():+5.1f} +- {196*d.std(ddof=1)/len(d)**.5:.1f}"
        for a, v in ok.items(): v = np.array(v, float); log(f"  {name} {a:30s} acc {100*v.mean():5.1f}  vs 14B {ci(v-nat)}  vs 1.7B {ci(v-sml)}")
        RES[f"acc|{name}"] = ok; save()

    log("PART 4: planted-fact recall vs context"); rng = random.Random(3); hs = sum(held, [])
    PL = ["Lisbon", "Oslo", "Denver", "Cairo", "Madrid", "Boston", "Dublin", "Tokyo"]; WD = "apple river silver garden window orange tiger coffee winter mountain piano bridge forest candle rocket butter".split()
    for n in ((128,) if TINY else (1024, 4096, 8192, 16384)):
        hit = {a: {"codes": [], "words": []} for a in names}
        for i in range(2 if TINY else 50):
            for kind in ("codes", "words"):
                ans = "".join(rng.choices("0123456789", k=5)) if kind == "codes" else rng.choice(WD); stem = f" The secret {kind[:-1]} for the {rng.choice(PL)} office is"
                o, at = rng.randrange(len(hs) - n), rng.randrange(20 if TINY else 50, int(n * .7 if TINY else n * .9)); d = hs[o:o + n]
                t = (d[:at] + tok.encode(f"{stem} {ans}.") + d[at:])[:n]; q = tok.encode("\n\nReminder:" + stem)
                for a, m, c in caches(t): hit[a][kind].append(int(found(ans, tok.decode(greedy(m, c, q, 12)))))
        for a in names: log(f"  recall@{n} {a:30s} codes {np.mean(hit[a]['codes']):.2f} words {np.mean(hit[a]['words']):.2f}")
        RES[f"recall|{n}"] = hit; save()
    log("ALL DONE")

if __name__ == "__main__": main()
