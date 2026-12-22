"""Do mapped keys shrink, and does putting them back where real keys live fix long-context recall? (Qwen3-0.6B -> 1.7B, Mac)

Least squares predicts averages, so mapped keys come out too small. Three closed-form repairs, keys only unless noted:
  scale   one number per head, matching the average spread of real keys
  OT      Gaussian optimal transport per head: the smallest move that gives mapped keys the covariance of real keys
  sphere  Qwen3 RMS-normalises keys, so real keys satisfy rms(k / gamma) = 1 exactly; rescale each mapped key to obey it
python manifold.py dev|test   (choose on dev; test uses other documents and seeds, and adds ARC and RACE)

Some gamma entries are almost 0, so checking real keys read back from the 16-bit cache magnifies rounding; the self-check uses 32-bit.
The same near-zero entries make "sphere" unsafe on the 14B map: see RESULTS.md.
"""
import json, random, sys, time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from kvmap import SRC, TGT, N_CAL, P, C, L, H, D, prefill, kv, apply_map, build_cache, cont_logp, score
from recall import MAPS, PLACES, greedy, found

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "dev"
NCAL, NKL, REC = (30, 15, {4096: 24}) if SPLIT == "dev" else (60, 36, {4096: 50, 8192: 30})

def psd(A, p):
    e, U = np.linalg.eigh(A); return (U * np.maximum(e, 1e-8 * e.max()) ** p) @ U.T
def ot(Sx, Sy, reg=0.):                               # the symmetric A with A Sx A = Sy; reg stops near-empty directions exploding
    Sx, Sy = (S + reg * np.trace(S) / len(S) * np.eye(len(S)) for S in (Sx, Sy))
    r, i = psd(Sx, .5), psd(Sx, -.5); return i @ psd(r @ Sy @ r, .5) @ i

def main():
    rng0 = np.random.default_rng(0); a, b = (np.cov(rng0.normal(size=(8, 99))) for _ in range(2)); T = ot(a, b); assert np.allclose(T @ a @ T, b, atol=1e-6)
    src_m, tok = load(SRC); tgt_m, _ = load(TGT)
    docs = [d for d in (tok.encode(t)[:P + C] for t in json.load(open("data/docs.json"))) if len(d) == P + C]
    held = docs[N_CAL:]; half = len(held) // 2; held = held[:half] if SPLIT == "dev" else held[half:]; print(SPLIT, "docs", len(held))
    z = mx.load(MAPS); maps = {(l, w): (z[f"{l}.{w}.W"], z[f"{l}.{w}.b"]) for l in range(L) for w in (0, 1)}
    gam = [tgt_m.model.layers[l].self_attn.k_norm.weight.astype(mx.float32) for l in range(L)]
    rms = lambda k, l: mx.sqrt(((k.reshape(-1, H, D) / gam[l]) ** 2).mean(-1, keepdims=True))

    for l in range(L):                                # the constraint really is exact
        x = tgt_m.model.layers[l].self_attn.k_norm(mx.random.normal((64, H, D))); assert mx.abs(rms(x, l) - 1).max().item() < 1e-2, l
    st, n, off = {}, 0, []                            # second moments per head, calibration documents only
    for d in docs[:NCAL]:
        t = kv(prefill(tgt_m, d), len(d)); m = apply_map(maps, 4, kv(prefill(src_m, d), len(d)))
        for l in range(L):
            for w in (0, 1):
                y, x = (q[l][w][1:].reshape(-1, H, D).transpose(1, 0, 2) for q in (t, m))
                new = [x.sum(1), y.sum(1), x.transpose(0, 2, 1) @ x, y.transpose(0, 2, 1) @ y, ((x - y) ** 2).sum((1, 2))]
                st[l, w] = [p + q for p, q in zip(st[l, w], new)] if (l, w) in st else new
            mx.eval(st[l, 0], st[l, 1])
        off.append([[float(rms(q[l][0][1:], l).mean()) for l in range(L)] for q in (m,)]); n += len(d) - 1
    off = np.array(off); print(f"rms(k/gamma): real keys 1 by construction, mapped keys {off.mean():.3f}, lowest layer {off.mean((0, 1)).min():.3f}")
    fix = {}
    for k, s in st.items():
        mu_x, mu_y, xx, yy, er = (np.array(a, dtype=np.float64) / n for a in s)
        cx, cy = xx - mu_x[:, :, None] * mu_x[:, None], yy - mu_y[:, :, None] * mu_y[:, None]
        tx, ty = (np.trace(c, axis1=1, axis2=2) for c in (cx, cy))
        fix[k] = dict(mu_x=mu_x, mu_y=mu_y, scale=np.sqrt(ty / tx), ot=np.stack([ot(p, q, .01) for p, q in zip(cx, cy)]), r2=1 - er / ty, var=tx / ty)
    for w, nm in enumerate("KV"): print(f"{nm}: R2 {np.mean([fix[l,w]['r2'] for l in range(L)]):.3f}, spread kept (variance ratio) {np.mean([fix[l,w]['var'] for l in range(L)]):.3f}")
    fx = {k: {a: mx.array(b.astype(np.float32)) for a, b in f.items()} for k, f in fix.items()}

    def move(x, k, how, t=1.):
        f = fx[k]; q = x.reshape(-1, H, D) - f["mu_x"]
        q2 = q * f["scale"][None, :, None] if how == "scale" else mx.einsum("nhd,hde->nhe", q, f["ot"])
        return (f["mu_y"] + (1 - t) * q + t * q2).reshape(x.shape)
    def sphere(x, l, t=1.): return (x.reshape(-1, H, D) * rms(x, l) ** -t).reshape(x.shape)
    def shuffled(x, l):                               # control: same factors, handed to the wrong tokens
        r = rms(x, l); return (x.reshape(-1, H, D) / r[mx.array(np.random.default_rng(l).permutation(len(x)))]).reshape(x.shape)
    arms = {"plain map": lambda m: m,
            "scale": lambda m: [(move(k, (l, 0), "scale"), v) for l, (k, v) in enumerate(m)],
            "OT": lambda m: [(move(k, (l, 0), "ot"), v) for l, (k, v) in enumerate(m)],
            "sphere": lambda m: [(sphere(k, l), v) for l, (k, v) in enumerate(m)],
            "sphere, shuffled (control)": lambda m: [(shuffled(k, l), v) for l, (k, v) in enumerate(m)],
            "sphere + scaled values": lambda m: [(sphere(k, l), move(v, (l, 1), "scale")) for l, (k, v) in enumerate(m)]}
    if SPLIT == "test": arms = {a: arms[a] for a in ("plain map", "scale", "sphere", "sphere, shuffled (control)")}   # fixed after dev, before any test score
    res = {"split": SPLIT, "kl": {a: [] for a in arms}, "recall": {}}
    for d in held[:NKL]:
        nat = prefill(tgt_m, d[:P]); m = apply_map(maps, 4, kv(prefill(src_m, d[:P]), P)); ref = cont_logp(tgt_m, prefill(tgt_m, d[:P]), d, P)
        for a, f in arms.items(): res["kl"][a].append(score(cont_logp(tgt_m, build_cache(tgt_m, f(m), nat, P), d, P), ref, mx.array(d[P + 1:]))[0])
    for a, v in res["kl"].items():
        q = np.array(v) - np.array(res["kl"]["plain map"]); print(f"KL {a:28s} {np.mean(v):.3f}  change {q.mean():+.4f} +- {1.96*q.std(ddof=1)/len(q)**.5:.4f}", flush=True)
    rng, stream = random.Random(11 if SPLIT == "dev" else 12), sum(held, [])
    for ctx, NREC in REC.items():
        hit, t0 = {a: [] for a in arms}, time.time()
        for _ in range(NREC):
            ans = "".join(rng.choices("0123456789", k=5)); stem = f" The secret code for the {rng.choice(PLACES)} office is"; s = rng.randrange(len(stream) - ctx); at = rng.randrange(50, int(ctx * .9))
            d = stream[s:s + ctx]; t = (d[:at] + tok.encode(f"{stem} {ans}.") + d[at:])[:ctx]; q = tok.encode("\n\nReminder:" + stem)
            nat = prefill(tgt_m, t[:1]); m = apply_map(maps, 4, kv(prefill(src_m, t), ctx)); mx.eval(m)
            for a, f in arms.items(): hit[a].append(found(ans, tok.decode(greedy(tgt_m, build_cache(tgt_m, f(m), nat, ctx), q, 12)))); mx.clear_cache()
        res["recall"][ctx] = hit; print(f"\ncodes found @ {ctx} (n={NREC}, {time.time()-t0:.0f}s)")
        for a, v in hit.items():
            b = hit["plain map"]; print(f"  {a:28s} {np.mean(v):.2f}   won {sum(x and not y for x, y in zip(v, b))}, lost {sum(y and not x for x, y in zip(v, b))}", flush=True)
        json.dump(res, open(f"results/mac/manifold_{SPLIT}.json", "w"))
    if SPLIT == "dev": return
    letters = [tok.encode(" " + c)[0] for c in "ABCDE"]; bench = json.load(open("data/bench.json"))   # same questions and prompt as bench.py: all transferred but "Answer:"
    for name in [k for k in bench if "endings" not in bench[k][0]]:
        ok = {a: [] for a in arms}
        for ex in bench[name]:
            t = tok.encode(ex["ctx"]); nat = prefill(tgt_m, t[:1]); m = apply_map(maps, 4, kv(prefill(src_m, t), len(t))); mx.eval(m)
            for a, f in arms.items():
                y = tgt_m(mx.array(tok.encode("Answer:"))[None], cache=build_cache(tgt_m, f(m), nat, len(t)))[0, -1]; ok[a].append(int(y[mx.array(letters[:ex["n"]])].argmax().item()) == ex["gold"])
        res[name] = ok; print(f"\n{name} (n={len(bench[name])})"); json.dump(res, open(f"results/mac/manifold_{SPLIT}.json", "w"))
        for a, v in ok.items(): q = np.array(v, float) - np.array(ok["plain map"], float); print(f"  {a:28s} {100*np.mean(v):.1f}   change {100*q.mean():+.1f} +- {196*q.std(ddof=1)/len(q)**.5:.1f}", flush=True)

if __name__ == "__main__": main()
