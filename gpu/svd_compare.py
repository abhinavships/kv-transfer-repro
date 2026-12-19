"""Ordinary vs data-aware SVD on the TRAINED 1.7B -> 14B map: how much of the map's output survives on text neither has seen?

Runs on a Mac (needs only the 1.7B). Also writes maps/factors_plain_r512.pt, the ordinary-SVD twin of factors_r512.pt, for stage6.py.
"""
import json, numpy as np, torch
import kv14b as b
b.DEV = DEV = "mps"
from transformers import AutoModelForCausalLM, AutoTokenizer
RANKS, N = (64, 128, 256, 384, 512), 16
tok = AutoTokenizer.from_pretrained(b.SRC)
docs = [d for d in (tok.encode(x)[:1024] for x in json.load(open("docs3k.json"))[500:560]) if len(d) == 1024][:N]; assert len(docs) == N   # compress_local.py calibrated on the first 60
m = AutoModelForCausalLM.from_pretrained(b.SRC, dtype=torch.bfloat16, attn_implementation="sdpa").to(DEV).eval(); src = b.Source(m); X = {(l, w): [] for l in range(28) for w in (0, 1)}
for d in docs:
    s = src(d, 28, keep=False)
    for k in X: X[k].append(s.kv(k[0])[k[1]][1:].half())
X = {k: torch.cat(v) for k, v in X.items()}; del m, src, s; torch.mps.empty_cache()
T, D = torch.load("maps/trained_1.7B_to_14B_k12_fp16.pt", map_location="cpu", mmap=True), torch.load("maps/factors_r512.pt", map_location="cpu", mmap=True); out, kept = {}, {k: {r: [[], []] for r in RANKS} for k in ("ordinary", "data-aware")}
for (t, w), (g, h, sc, c) in sorted(T.items()):
    W, o = h.float().to(DEV) * float(sc), D[t, w]; x = torch.cat([X[l, w] for l in g[1]], 1).float(); y = x @ W; c = c.to(DEV); tot = (y - y.mean(0)).square().sum()
    _, V = np.linalg.eigh((W.T @ W).cpu().double().numpy()); V = torch.tensor(V[:, ::-1][:, :512].copy(), dtype=torch.float32).to(DEV)      # right singular vectors of W
    E = o["B"][0].float().to(DEV) * o["B"][1]; E = (E / E.norm(dim=1, keepdim=True)).T; mu = o["b"].to(DEV) - c
    for r in RANKS:
        kept["ordinary"][r][w].append(float(1 - (y - y @ V[:, :r] @ V[:, :r].T).square().sum() / tot)); z = y - mu; kept["data-aware"][r][w].append(float(1 - (z - z @ E[:, :r] @ E[:, :r].T).square().sum() / tot))
    A, B = (W @ V).cpu(), V.T.cpu(); sa, sb = float(A.abs().max()), float(B.abs().max()); out[t, w] = dict(g=g, A=((A / sa).half(), sa), B=((B / sb).half(), sb), b=c.cpu(), b_in=torch.zeros(512), rx=o["rx"], ry=o["ry"])
torch.save(out, "maps/factors_plain_r512.pt"); R = {k: {r: [round(float(np.mean(z)), 4) for z in v] for r, v in q.items()} for k, q in kept.items()}; json.dump(R, open("svd_compare.json", "w"))
for r in RANKS: print(f"rank {r:4d}  ordinary K {R['ordinary'][r][0]:.3f} V {R['ordinary'][r][1]:.3f}   data-aware K {R['data-aware'][r][0]:.3f} V {R['data-aware'][r][1]:.3f}")
