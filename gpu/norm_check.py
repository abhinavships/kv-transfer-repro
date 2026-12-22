"""Are the trained 1.7B -> 14B map's keys still too small? Real 14B keys satisfy rms(k / gamma) = 1 by construction. Mac GPU, no 14B needed.
python norm_check.py gamma14b.json   (gamma = the 14B's k_norm weights, {layer: [128 numbers]})"""
import json, sys, torch
import kv14b as b
b.DEV = DEV = "mps"
from transformers import AutoModelForCausalLM, AutoTokenizer
G = {int(k): torch.tensor(v) for k, v in json.load(open(sys.argv[1])).items()}; tok = AutoTokenizer.from_pretrained(b.SRC)
docs = [d for d in (tok.encode(x)[:1024] for x in json.load(open("docs3k.json"))[500:510]) if len(d) == 1024][:3]
m = AutoModelForCausalLM.from_pretrained(b.SRC, dtype=torch.bfloat16, attn_implementation="sdpa").to(DEV).eval(); src = b.Source(m); X = {l: [] for l in range(28)}
for d in docs:
    s = src(d, 28, keep=False)
    for l in X: X[l].append(s.kv(l)[0][1:].cpu())
X = {l: torch.cat(v) for l, v in X.items()}; del m, src, s; torch.mps.empty_cache()
T, S = (torch.load(f"maps/{f}", map_location="cpu", mmap=True) for f in ("trained_1.7B_to_14B_k12_fp16.pt", "factors_r512.pt")); out = {"full": [], "rank 512": []}
for t in range(40):
    g, h, sc, c = T[t, 0]; x = torch.cat([X[l] for l in g[1]], 1).to(DEV); o = S[t, 0]; A, B = (o[k][0].to(DEV).float() * o[k][1] for k in "AB")
    for n, y in (("full", x @ (h.to(DEV).float() * float(sc)) + c.to(DEV)), ("rank 512", (x @ A + o["b_in"].to(DEV)) @ B + o["b"].to(DEV))):
        q = (y.view(-1, 8, 128) / G[t].to(DEV)).square().mean(-1).sqrt().cpu(); out[n].append([q.mean().item(), q.std().item(), q.quantile(.05).item()])
for n, v in out.items(): v = torch.tensor(v); print(f"{n:9s} rms(k/gamma): mean {v[:,0].mean():.3f}, lowest layer {v[:,0].min():.3f}, highest {v[:,0].max():.3f}, spread between tokens {v[:,1].mean():.3f}, 5th percentile {v[:,2].mean():.3f}   (real = 1)")
json.dump(out, open("norm_check.json", "w"))
