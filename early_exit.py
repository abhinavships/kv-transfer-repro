"""(1) run only the first m source layers, (2) compress maps in the metric the target's attention reads.

Target layers t < m-1 use the usual KV->KV maps. Later ones are predicted from four hidden states of the
truncated source (embedding, m//2, m-3, m), one feature matrix shared by all of them.
Sweep on DEV docs; `--confirm` evaluates chosen arms on untouched docs.
"""
import json, os, random, sys, time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache
from kvmap import SRC, TGT, N_CAL, P, C, L, H, D, F, rope, prefill, kv, feats, apply_map, build_cache, cont_logp, score
from recall import MAPS, LEN, PLACES, WORDS, greedy, found

EXITS, RANKS, LAM = (7, 14, 18, 21), (128, 256), 1e-3
LATE = "data/maps_late.safetensors"
depths = lambda m: (0, m // 2, m - 3, m)

def run_layers(model, toks, m, on_layer=None):
    """First m layers only. Returns (cache, hidden states [0..m])."""
    cache, h = make_prompt_cache(model), model.model.embed_tokens(mx.array(toks)[None])
    mask, hs = create_attention_mask(h, cache[0]), [h]
    for layer, c in zip(model.model.layers[:m], cache):
        if on_layer: on_layer(len(hs) - 1, layer, h)
        h = layer(h, mask, c); hs.append(h)
    return cache[:m], hs

def late_x(hs, m):
    xs = [hs[i][0].astype(mx.float32) for i in depths(m)]
    return mx.concatenate([x / mx.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) for x in xs], axis=1)

def solve(XX, XY, sx, sy, n):
    XX, XY, sx, sy = (np.array(a, dtype=np.float64) for a in (XX, XY, sx, sy))
    mu, my = sx / n, sy / n; A = XX / n - np.outer(mu, mu)
    W = np.linalg.solve(A + LAM * np.trace(A) / len(A) * np.eye(len(A)), XY / n - np.outer(mu, my))
    return mx.array(W.astype(np.float32)), mx.array((my - mu @ W).astype(np.float32))

def fit_late(src_m, tgt_m, docs):
    n, X2, XY, sy = 0, {}, {}, {}
    add = lambda S, k, v: S.__setitem__(k, S[k] + v if k in S else v)
    for i, d in enumerate(docs):
        _, hs = run_layers(src_m, d, max(EXITS)); t = kv(prefill(tgt_m, d), len(d))
        for m in EXITS:
            X = late_x(hs, m)[1:]; add(X2, m, X.T @ X); add(X2, (m, "s"), X.sum(0))
            for l in range(m - 1, L):
                for w in (0, 1): add(XY, (m, l, w), X.T @ t[l][w][1:])
        for l in range(L):
            for w in (0, 1): add(sy, (l, w), t[l][w][1:].sum(0))
        mx.eval(X2, XY, sy); n += len(d) - 1
        if i % 50 == 0: print("late calib", i, f"{mx.get_active_memory()/1e9:.1f}GB", flush=True)
    return {k: solve(X2[k[0]], XY.pop(k), X2[k[0], "s"], sy[k[1:]], n) for k in list(XY)}

class Maps:
    """m=L is the full source. Each entry is (A, B or None, b)."""
    def __init__(self, full, late, m):
        self.m = m
        self.t = {(l, w): (*(full[l, w] if l < m - 1 or m == L else late[m, l, w]), None) for l in range(L) for w in (0, 1)}
        self.t = {k: (W, None, b) for k, (W, b, _) in self.t.items()}
    def is_late(self, l): return self.m < L and l >= self.m - 1
    def __call__(self, src_m, toks):
        cache, hs = run_layers(src_m, toks, self.m)
        s = kv(cache, len(toks)); X = late_x(hs, self.m) if self.m < L else None
        out = []
        for l in range(L):
            p = []
            for w in (0, 1):
                A, B, b = self.t[l, w]; y = (X if self.is_late(l) else feats(s, l, w)) @ A
                p.append((y if B is None else y @ B) + b)
            out.append(tuple(p))
        return out

def output_stats(maps, src_m, docs):
    mu, S, n = {}, {}, 0
    for d in docs:
        for l, p in enumerate(maps(src_m, d)):
            for w in (0, 1):
                y = p[w][1:]; mu[l, w] = mu.get((l, w), 0) + y.sum(0); S[l, w] = S.get((l, w), 0) + y.T @ y
        mx.eval(mu, S); n += len(d) - 1
    out = {}
    for k in S:
        m = np.array(mu[k], dtype=np.float64) / n; out[k] = (m, np.array(S[k], dtype=np.float64) / n - np.outer(m, m))
    return out

def read_metric(tgt_m, docs):
    """K: second moment of queries after a random relative rotation (what k is dotted with). V: W_o^T W_o. Per KV head."""
    Q = {}
    def grab(l, layer, h):
        a = layer.self_attn; q = a.q_norm(a.q_proj(layer.input_layernorm(h)).reshape(1, h.shape[1], a.n_heads, D)).transpose(0, 2, 1, 3).astype(mx.float32)
        g = a.n_heads // H
        for _ in range(4):
            r = mx.fast.rope(q.transpose(2, 1, 0, 3), D, traditional=False, base=1e6, scale=1.0, offset=mx.array(np.random.default_rng(0).integers(1, P, q.shape[2])))
            r = r.transpose(1, 0, 2, 3).reshape(H, -1, D) if g == 1 else r.transpose(1, 0, 2, 3).reshape(H, g * q.shape[2], D)
            Q[l] = Q.get(l, 0) + r.transpose(0, 2, 1) @ r
        mx.eval(Q[l])
    for d in docs: run_layers(tgt_m, d, L, grab)
    M = {}
    for l, layer in enumerate(tgt_m.model.layers):
        a = layer.self_attn; g = a.n_heads // H
        Wo = np.array(a.o_proj.weight.astype(mx.float32), dtype=np.float64).reshape(-1, H, g, D)   # out x head x D
        Vb = np.einsum("ohgi,ohgj->hij", Wo, Wo); Kb = np.array(Q[l], dtype=np.float64)
        for w, blocks in ((0, Kb), (1, Vb)):
            full = np.zeros((F, F))
            for h in range(H): full[h*D:(h+1)*D, h*D:(h+1)*D] = blocks[h]
            M[l, w] = full
    return M

def compress(maps, stats, r, metric=None):
    out = Maps.__new__(Maps); out.m, out.t = maps.m, {}
    for k, (W, _, b) in maps.t.items():
        mu, S = stats[k]; Wn, bn = np.array(W, dtype=np.float64), np.array(b, dtype=np.float64)
        if metric is None: N = Ni = np.eye(F)
        else:
            M = metric[k] + 0.02 * np.trace(metric[k]) / F * np.eye(F)
            e, U = np.linalg.eigh(M); N, Ni = (U * e**.5) @ U.T, (U * e**-.5) @ U.T
        E = np.linalg.eigh(N @ S @ N)[1][:, ::-1][:, :r[k[1]] if isinstance(r, tuple) else r]   # r may be (rank_K, rank_V)
        A, B = Wn @ N @ E, E.T @ Ni                          # y ~ mu + (y - mu) N E E^T N^-1
        out.t[k] = (mx.array(A.astype(np.float32)), mx.array(B.astype(np.float32)), mx.array((mu + (bn - mu) @ N @ E @ B).astype(np.float32)))
    mx.eval([x for v in out.t.values() for x in v]); return out

def evaluate(arms, src_m, tgt_m, tok, docs, seed, reps):
    kl, rec, rng = {n: [] for n in arms}, {(n, k): [] for n in arms for k in ("codes", "words")}, random.Random(seed)
    for i, d in enumerate(docs):
        print(f"scored {i}/{len(docs)} docs", flush=True)
        nat = prefill(tgt_m, d[:P]); gold = mx.array(d[P + 1:]); ref = cont_logp(tgt_m, prefill(tgt_m, d[:P]), d, P)
        for n, f in arms.items():
            kl[n].append(score(cont_logp(tgt_m, build_cache(tgt_m, f(src_m, d[:P]), nat, P), d, P), ref, gold)[0])
        for kind in ("codes", "words") * reps:
            ans = "".join(rng.choices("0123456789", k=5)) if kind == "codes" else rng.choice(WORDS)
            stem = f" The secret {kind[:-1]} for the {rng.choice(PLACES)} office is"; at = rng.randrange(50, 500)
            ctx = (d[:at] + tok.encode(f"{stem} {ans}.") + d[at:])[:LEN]; q = tok.encode("\n\nReminder:" + stem); nat = prefill(tgt_m, ctx[:1])
            for n, f in arms.items(): rec[n, kind].append(found(ans, tok.decode(greedy(tgt_m, build_cache(tgt_m, f(src_m, ctx), nat, LEN), q, 12))))
    print(f"{'arm':26s} {'KL':>6s} {'+-95':>6s} {'codes':>6s} {'words':>6s}  (docs={len(docs)}, recall n={len(docs)*reps} each)")
    for n in arms:
        a = np.array(kl[n]); print(f"{n:26s} {a.mean():6.3f} {1.96*a.std(ddof=1)/len(a)**.5:6.3f} {np.mean(rec[n,'codes']):6.2f} {np.mean(rec[n,'words']):6.2f}", flush=True)

def latency(arms, src_m, tgt_m, stream, ctxs=(1024, 4096, 8192), reps=5):
    """Real end-to-end TTFT; arms are interleaved so drift hits all of them equally."""
    print(f"\nTTFT s (median of {reps-1}, interleaved)")
    for n in ctxs:
        d = stream[:n]; last = mx.array(d[-1:])[None]; T = {}
        for _ in range(reps):
            t = time.perf_counter(); c = prefill(tgt_m, d[:-1]); mx.eval(tgt_m(last, cache=c)); T.setdefault("native", []).append(time.perf_counter() - t); del c
            for name, f in arms.items():
                t = time.perf_counter(); c = build_cache(tgt_m, f(src_m, d[:-1]), prefill(tgt_m, d[:1]), n - 1)
                mx.eval(tgt_m(last, cache=c)); T.setdefault(name, []).append(time.perf_counter() - t); del c
        med = {k: float(np.median(v[1:])) for k, v in T.items()}
        for k, v in med.items(): print(f"{n:6d} {k:26s} {v:7.3f} {med['native']/v:5.2f}x", flush=True)

def setup():
    src_m, tok = load(SRC); tgt_m, _ = load(TGT)
    docs = [d for d in (tok.encode(t)[:P + C] for t in json.load(open("data/docs.json"))) if len(d) == P + C]
    z = mx.load(MAPS); full = {(l, w): (z[f"{l}.{w}.W"], z[f"{l}.{w}.b"]) for l in range(L) for w in (0, 1)}
    if not os.path.exists(LATE):
        mx.save_safetensors(LATE, {".".join(map(str, k)) + "." + n: a for k, p in fit_late(src_m, tgt_m, docs[:N_CAL]).items() for n, a in zip("Wb", p)})
    z = mx.load(LATE); late = {(m, l, w): (z[f"{m}.{l}.{w}.W"], z[f"{m}.{l}.{w}.b"]) for m in EXITS for l in range(m - 1, L) for w in (0, 1)}
    print("docs available", len(docs), flush=True)
    return src_m, tgt_m, tok, docs, full, late

def main():
    src_m, tgt_m, tok, docs, full, late = setup(); cal, dev = docs[:30], docs[N_CAL:N_CAL + 40]
    base = Maps(full, late, L); met = read_metric(tgt_m, docs[:10]); st = output_stats(base, src_m, cal)
    arms = {"full source, full map": base}
    for r in RANKS: arms[f"full source, data r={r}"] = compress(base, st, r); arms[f"full source, query r={r}"] = compress(base, st, r, met)
    for m in EXITS[::-1]: arms[f"exit {m}/28, full map"] = Maps(full, late, m)
    for m in (18, 14):
        e = arms[f"exit {m}/28, full map"]; arms[f"exit {m}/28, query r=256"] = compress(e, output_stats(e, src_m, cal), 256, met)
    print("maps ready", flush=True)
    evaluate(arms, src_m, tgt_m, tok, dev, seed=1, reps=1)
    latency({k: arms[k] for k in ("full source, full map", "full source, query r=256", "exit 18/28, query r=256", "exit 14/28, query r=256")}, src_m, tgt_m, sum(docs, []))

if __name__ == "__main__": main()
