"""Cross-model KV transfer (Qwen3-0.6B -> Qwen3-1.7B) with a closed-form ridge map.

Recipe: arXiv 2608.03893 (RoPE-stripped keys, multi-layer sources, ridge) plus the
native sink token / native tail described in OneTriangle's cache-transfer post.
"""
import json, sys, time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

SRC, TGT = "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"
L, H, D, THETA = 28, 8, 128, 1e6   # identical in both models (asserted in main)
F = H * D
KMAX, P, C = 4, 768, 256
mx.set_cache_limit(1 << 30)
N_CAL, N_TEST = 300, 60

def rope(x, offset=0, inverse=False):
    if inverse:  # rotate by -(offset + i)
        return mx.fast.rope(x, D, traditional=False, base=THETA, scale=-1.0, offset=offset)
    return mx.fast.rope(x, D, traditional=False, base=THETA, scale=1.0, offset=offset)

def prefill(model, toks):
    c = make_prompt_cache(model)
    model.model(mx.array(toks)[None], cache=c)   # skips the lm_head
    mx.eval([x.state for x in c])
    return c

def kv(cache, n):
    """Per layer (RoPE-free K, V), each [n, F] float32."""
    out = []
    for c in cache:
        k = rope(c.keys[:, :, :n].astype(mx.float32), inverse=True)
        v = c.values[:, :, :n].astype(mx.float32)
        out.append(tuple(a[0].transpose(1, 0, 2).reshape(n, F) for a in (k, v)))
    return out

def sources(t):  # nearest layers first, so k=1,2 are leading sub-blocks of k=4
    return sorted(range(L), key=lambda s: (abs(s - t), s))[:KMAX]

def feats(src, t, w, k=KMAX):
    return mx.concatenate([src[s][w] for s in sources(t)[:k]], axis=1)

def fit(src_m, tgt_m, docs, ks, lams):
    n, S = 0, {}
    for i, d in enumerate(docs):
        s, t = kv(prefill(src_m, d), len(d)), kv(prefill(tgt_m, d), len(d))
        for l in range(L):
            for w in (0, 1):
                X, Y = feats(s, l, w)[1:], t[l][w][1:]     # position 0 is the sink: outlier, always native
                new = [X.T @ X, X.T @ Y, X.sum(0), Y.sum(0)]
                S[l, w] = [a + b for a, b in zip(S[l, w], new)] if (l, w) in S else new
            mx.eval(S[l, 0], S[l, 1])
        n += len(d) - 1
        if i % 50 == 0: print("calib", i, f"{mx.get_active_memory()/1e9:.1f}GB", flush=True)
    maps = {(k, lam): {} for k in ks for lam in lams}
    for (l, w) in list(S):
        XX, XY, sx, sy = (np.array(a, dtype=np.float64) for a in S.pop((l, w)))
        mxv, myv = sx / n, sy / n
        XX, XY = XX / n - np.outer(mxv, mxv), XY / n - np.outer(mxv, myv)
        for k in ks:
            f = k * F
            A = XX[:f, :f]
            for lam in lams:
                W = np.linalg.solve(A + lam * np.trace(A) / f * np.eye(f), XY[:f])
                maps[k, lam][l, w] = (mx.array(W.astype(np.float32)), mx.array((myv - mxv[:f] @ W).astype(np.float32)))
    return maps

def apply_map(m, k, src):
    return [tuple(feats(src, l, w, k) @ m[l, w][0] + m[l, w][1] for w in (0, 1)) for l in range(L)]

def build_cache(model, layers, native, n):
    """Cache holding native position 0 plus mapped positions 1..n-1."""
    cache = make_prompt_cache(model)
    for c, (k, v), nat in zip(cache, layers, native):
        k, v = (a[:n].reshape(1, n, H, D).transpose(0, 2, 1, 3) for a in (k, v))
        k = rope(k).astype(mx.bfloat16); v = v.astype(mx.bfloat16)
        c.update_and_fetch(mx.concatenate([nat.keys[:, :, :1], k[:, :, 1:]], 2),
                           mx.concatenate([nat.values[:, :, :1], v[:, :, 1:]], 2))
    return cache

def cont_logp(model, cache, toks, start):
    """log-probs predicting toks[P+1:], feeding toks[start:] on top of `cache`."""
    z = model(mx.array(toks[start:-1])[None], cache=cache)[0, -(len(toks) - P - 1):].astype(mx.float32)
    return z - mx.logsumexp(z, -1, keepdims=True)

def score(lp, ref, gold):
    return [(mx.exp(ref) * (ref - lp)).sum(-1).mean().item(),
            -mx.take_along_axis(lp, gold[:, None], 1).mean().item(),
            (lp.argmax(-1) == ref.argmax(-1)).mean().item()]

def main():
    src_m, tok = load(SRC); tgt_m, _ = load(TGT)
    for m in (src_m, tgt_m):
        a = m.args; assert (a.num_hidden_layers, a.num_key_value_heads, a.head_dim, a.rope_theta) == (L, H, D, THETA)
    docs = [tok.encode(d)[:P + C] for d in json.load(open("data/docs.json"))]
    docs = [d for d in docs if len(d) == P + C]
    if "--smoke" in sys.argv: cal, test = docs[:12], docs[14:17]
    else:
        assert len(docs) >= N_CAL + N_TEST, len(docs)
        cal, test = docs[:N_CAL], docs[N_CAL:][:N_TEST]

    # self-checks: RoPE inversion is exact, and an identity round trip reproduces native logits
    x = mx.random.normal((1, H, 900, D)); assert mx.abs(rope(rope(x), inverse=True) - x).max().item() < 1e-2
    nat = prefill(tgt_m, test[0][:P])
    rt = build_cache(tgt_m, kv(nat, P), nat, P)
    a, b = cont_logp(tgt_m, rt, test[0], P), cont_logp(tgt_m, prefill(tgt_m, test[0][:P]), test[0], P)
    kl = (mx.exp(b) * (b - a)).sum(-1).mean().item(); print("round-trip KL", kl); assert kl < 0.02

    ks, lams = (1, 2, 4), (1e-3,)   # ponytail: one fixed relative lambda; sweep if the fit looks data-limited
    t0 = time.time(); maps = fit(src_m, tgt_m, cal, ks, lams); print(f"fit {time.time()-t0:.0f}s", flush=True)

    def evaluate(arms, ds):
        res = {}
        for d in ds:
            gold = mx.array(d[P + 1:])
            nat = prefill(tgt_m, d[:P]); natkv = kv(nat, P); s = kv(prefill(src_m, d[:P]), P)
            ref = cont_logp(tgt_m, prefill(tgt_m, d[:P]), d, P)
            for name, fn in arms.items():
                res.setdefault(name, []).append(score(fn(d, nat, natkv, s), ref, gold))
        return {n: np.array(v) for n, v in res.items()}

    def mapped(k, lam, tail=0, mode="kv"):
        def f(d, nat, natkv, s):
            m = apply_map(maps[k, lam], k, s)
            if mode == "k": m = [(a[0], b[1]) for a, b in zip(m, natkv)]
            if mode == "v": m = [(b[0], a[1]) for a, b in zip(m, natkv)]
            return cont_logp(tgt_m, build_cache(tgt_m, m, nat, P - tail), d, P - tail)
        return f
    best = dict.fromkeys(ks, lams[0])

    def tail_only(n): return lambda d, *_: cont_logp(tgt_m, make_prompt_cache(tgt_m), d, P - n)
    arms = {"native 1.7B": lambda d, *_: cont_logp(tgt_m, prefill(tgt_m, d[:P]), d, P),
            "source 0.6B alone": lambda d, *_: cont_logp(src_m, prefill(src_m, d[:P]), d, P),
            "no context": tail_only(0)}
    for k in ks: arms[f"mapped k={k}"] = mapped(k, best[k])
    arms["mapped K, native V"] = mapped(4, best[4], mode="k")
    arms["native K, mapped V"] = mapped(4, best[4], mode="v")
    for n in (16, 64, 128):
        arms[f"mapped + native tail {n}"] = mapped(4, best[4], tail=n)
        arms[f"tail {n} only"] = tail_only(n)
    r = evaluate(arms, test)
    print(f"\n{'arm':28s} {'KL':>7s} {'+-95':>6s} {'NLL':>7s} {'top1':>6s}   (n={len(test)} docs)")
    for n, a in r.items():
        m, ci = a.mean(0), 1.96 * a.std(0, ddof=1) / len(a) ** .5
        print(f"{n:28s} {m[0]:7.3f} {ci[0]:6.3f} {m[1]:7.3f} {m[2]:6.3f}")
    def paired(a, b):
        d = r[a][:, 1] - r[b][:, 1]; print(f"NLL({a}) - NLL({b}) = {d.mean():+.4f} +- {1.96*d.std(ddof=1)/len(d)**.5:.4f}")
    paired("mapped k=4", "source 0.6B alone")
    for n in (16, 64, 128): paired(f"mapped + native tail {n}", "source 0.6B alone"); paired(f"mapped + native tail {n}", f"tail {n} only")

    for k in (1, 2): del maps[k, best[k]]
    mx.clear_cache()
    # latency: time to first token, sequential source prefill -> map -> one target step
    base = sum(docs, [])
    def med(f): return float(np.median([f() for _ in range(4)][1:]))
    print(f"\n{'ctx':>6s} {'native s':>9s} {'src s':>7s} {'transfer s':>10s} {'speedup':>7s}")
    for n in (1024, 4096, 8192):
        d = base[:n]
        def t_nat():
            t = time.perf_counter(); c = prefill(tgt_m, d[:-1]); mx.eval(tgt_m(mx.array(d[-1:])[None], cache=c)); return time.perf_counter() - t
        def t_src():
            t = time.perf_counter(); prefill(src_m, d[:-1]); return time.perf_counter() - t
        def t_tr():
            t = time.perf_counter(); s = kv(prefill(src_m, d[:-1]), n - 1); sink = prefill(tgt_m, d[:1])
            c = build_cache(tgt_m, apply_map(maps[4, best[4]], 4, s), sink, n - 1)
            mx.eval(tgt_m(mx.array(d[-1:])[None], cache=c)); return time.perf_counter() - t
        a, b, c = med(t_nat), med(t_src), med(t_tr); print(f"{n:6d} {a:9.3f} {b:7.3f} {c:10.3f} {a/c:6.2f}x", flush=True)

if __name__ == "__main__": main()
