"""Factor the trained 12-layer map into rank-512 pieces, offline: y = XW + c ~ (X A) B + c'.

Directions are ordered by variance of the mapped outputs on calibration text, so lower ranks are just leading columns.
Needs only the source model (the mapped outputs depend on nothing else). Runs on Apple MPS.
"""
import json, time
import numpy as np, torch
import kv14b as b
b.DEV = DEV = "mps"
from transformers import AutoModelForCausalLM, AutoTokenizer
R, N, F = 512, 24, b.F
tok = AutoTokenizer.from_pretrained(b.SRC)
docs = [d for d in (tok.encode(x)[:1024] for x in json.load(open("docs3k.json"))[:60]) if len(d) == 1024][:N]; assert len(docs) == N
m = AutoModelForCausalLM.from_pretrained(b.SRC, dtype=torch.bfloat16, attn_implementation="sdpa").to(DEV).eval(); src = b.Source(m)
X = {(l, w): [] for l in range(28) for w in (0, 1)}
for d in docs:
    s = src(d, 28, keep=False)
    for l in range(28):
        for w in (0, 1): X[l, w].append(s.kv(l)[w][1:].half())
X = {k: torch.cat(v) for k, v in X.items()}; del m, src, s; torch.mps.empty_cache(); print("activations", sum(x.numel() for x in X.values()) * 2 / 1e9, "GB", flush=True)
T = torch.load("maps/trained_1.7B_to_14B_k12_fp16.pt", map_location="cpu", mmap=True); out, en = {}, {r: ([], []) for r in (64, 128, 256, 384, 512)}
for i, ((t, w), (g, h, sc, c)) in enumerate(sorted(T.items())):
    W = h.float().to(DEV) * float(sc); x = torch.cat([X[l, w] for l in g[1]], 1).float(); y = x @ W + c.to(DEV)
    mu = y.mean(0); S = ((y - mu).T @ (y - mu) / len(y)).cpu().double().numpy(); ry = float(y.square().mean().sqrt()); rx = float(x.square().mean().sqrt())
    e, E = np.linalg.eigh(S); e, E = e[::-1], E[:, ::-1][:, :R].copy()
    for r in en: en[r][w].append(e[:r].sum() / e.sum())
    Et = torch.tensor(E, dtype=torch.float32); A = (W @ Et.to(DEV)).cpu(); std = torch.tensor(np.sqrt(np.maximum(e[:R], 1e-12)).copy(), dtype=torch.float32)
    # store so that x @ A has unit variance per direction; b is applied around the mean: y ~ mu + (xW + c - mu) E E^T
    out[t, w] = dict(g=g, A=(A / std), B=(Et.T * std[:, None]), b=mu.cpu(), b_in=((c - mu.cpu()) @ Et) / std, rx=rx, ry=ry)
    if i % 20 == 0: print(i, flush=True)
    if i == 40:
        o = out[t, w]; y2 = (x.cpu() @ o["A"] + o["b_in"]) @ o["B"] + o["b"]; print("check t,w", t, w, "rel err", float((y2 - y.cpu()).norm() / (y.cpu() - mu.cpu()).norm()), "expected", (1 - en[512][w][-1]) ** .5)
for o in out.values():
    for k in ("A", "B"): s = o[k].abs().max(); o[k] = ((o[k] / s).half(), float(s))
torch.save(out, "maps/factors_r512.pt")
print("variance kept (K, V):", {r: (round(float(np.mean(a)), 4), round(float(np.mean(v)), 4)) for r, (a, v) in en.items()})
