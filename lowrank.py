"""Low-rank KV maps: W (4096x1024) ~ A (4096xr) @ B (rx1024).

svd : truncated SVD of W (best for the weights, ignores the data)
data: project W onto the top-r principal directions of the mapped outputs (reduced-rank regression)
"""
import json, random, time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from kvmap import SRC, TGT, N_CAL, P, C, L, prefill, kv, apply_map, build_cache, cont_logp, score, feats
from recall import MAPS, LEN, PLACES, greedy, found

RANKS, N_KL, N_REC = (32, 64, 128, 256, 512), 30, 60

def apply_lr(m, src):
    return [tuple((feats(src, l, w) @ m[l, w][0]) @ m[l, w][1] + m[l, w][2] for w in (0, 1)) for l in range(L)]

def main():
    src_m, tok = load(SRC); tgt_m, _ = load(TGT)
    docs = [d for d in (tok.encode(t)[:P + C] for t in json.load(open("data/docs.json"))) if len(d) == P + C]
    z = mx.load(MAPS); full = {(l, w): (z[f"{l}.{w}.W"], z[f"{l}.{w}.b"]) for l in range(L) for w in (0, 1)}
    cov = {}                                         # output covariance, calibration docs only
    for d in docs[:30]:
        for l, p in enumerate(apply_map(full, 4, kv(prefill(src_m, d), len(d)))):
            for w in (0, 1):
                y = p[w][1:] - full[l, w][1]; cov[l, w] = cov.get((l, w), 0) + y.T @ y   # about the bias
            mx.eval(cov[l, 0], cov[l, 1])
    maps, energy = {}, {r: [[], []] for r in RANKS}
    for key, (W, b) in full.items():
        Wn = np.array(W, dtype=np.float64)
        U, S, Vt = np.linalg.svd(Wn, full_matrices=False)
        ev, E = np.linalg.eigh(np.array(cov[key], dtype=np.float64)); ev, E = ev[::-1], E[:, ::-1]
        for r in RANKS:
            energy[r][key[1]].append(ev[:r].sum() / ev.sum())
            for n, (A, B) in {"svd": (U[:, :r] * S[:r], Vt[:r]), "data": (Wn @ E[:, :r], E[:, :r].T)}.items():
                maps.setdefault((n, r), {})[key] = (mx.array(A.astype(np.float32)), mx.array(B.astype(np.float32)), b)
    mx.eval(maps)
    print("output energy kept (K, V):", {r: tuple(round(float(np.mean(e)), 3) for e in energy[r]) for r in RANKS}, flush=True)
    arms = {"full": lambda s: apply_map(full, 4, s)}
    for n in ("svd", "data"):
        for r in RANKS: arms[f"{n} r={r}"] = lambda s, m=maps[n, r]: apply_lr(m, s)

    kl = {n: [] for n in arms}; rec = {n: [] for n in arms}
    for d in docs[N_CAL:][:N_KL]:
        nat = prefill(tgt_m, d[:P]); s = kv(prefill(src_m, d[:P]), P); gold = mx.array(d[P + 1:])
        ref = cont_logp(tgt_m, prefill(tgt_m, d[:P]), d, P)
        for n, f in arms.items(): kl[n].append(score(cont_logp(tgt_m, build_cache(tgt_m, f(s), nat, P), d, P), ref, gold)[0])
    rng = random.Random(0)
    for d in docs[N_CAL:][:N_REC]:
        ans = "".join(rng.choices("0123456789", k=5)); stem = f" The secret code for the {rng.choice(PLACES)} office is"
        at = rng.randrange(50, 500)
        ctx = (d[:at] + tok.encode(f"{stem} {ans}.") + d[at:])[:LEN]; q = tok.encode("\n\nReminder:" + stem)
        nat = prefill(tgt_m, ctx[:1]); s = kv(prefill(src_m, ctx), LEN)
        for n, f in arms.items(): rec[n].append(found(ans, tok.decode(greedy(tgt_m, build_cache(tgt_m, f(s), nat, LEN), q, 12))))
    s8 = kv(prefill(src_m, sum(docs, [])[:8192]), 8192); mx.eval(s8)
    def ms(f):
        t = []
        for _ in range(4): a = time.perf_counter(); mx.eval(f(s8)); t.append(time.perf_counter() - a)
        return 1e3 * float(np.median(t[1:]))
    print(f"{'map':12s} {'KL':>6s} {'+-95':>6s} {'codes':>6s} {'map ms @8K':>11s} {'params':>7s}   (KL n={N_KL}, codes n={N_REC})")
    for n, f in arms.items():
        a = np.array(kl[n]); r = int(n.split("=")[1]) if "=" in n else None
        print(f"{n:12s} {a.mean():6.3f} {1.96*a.std(ddof=1)/len(a)**.5:6.3f} {np.mean(rec[n]):6.2f} {ms(f):11.0f} {56*((4096+1024)*r if r else 4096*1024)/1e6:6.0f}M", flush=True)

if __name__ == "__main__": main()
