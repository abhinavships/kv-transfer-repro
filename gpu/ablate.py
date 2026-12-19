"""Which change made the map fast: SVD, 16-bit maths, or the leaner code? Same code path, random weights of the real shape (timing only)."""
import json, time, numpy as np, torch, kv14b as b, stage4 as s4
from kv14b import DEV, TINY, prefill, step, Source, content
from transformers import AutoModelForCausalLM, AutoTokenizer
import stage2 as s2
class Full(s4.LowRank):
    def __init__(self, groups, dt): self.dt = dt; self.W = {k: torch.randn(12288, 1024, device=DEV, dtype=dt) / 500 for k in groups}; self.g = groups; self.c = torch.zeros(1024, device=DEV, dtype=dt)
    def __call__(self, s, l, w):
        if not hasattr(s, "_b"): s._b = {}
        for i in self.g[l, w]:
            if i not in s._b: s._b[i] = tuple(x.to(self.dt) for x in content(s.c, i))
        return torch.cat([s._b[i][w] for i in self.g[l, w]], 1) @ self.W[l, w] + self.c
tok = AutoTokenizer.from_pretrained(b.TGT); ld = lambda n: AutoModelForCausalLM.from_pretrained(n, dtype=torch.bfloat16, device_map=DEV, attn_implementation="sdpa").eval().requires_grad_(False); s_m, t_m = ld(b.SRC), ld(b.TGT); src = Source(s_m); torch.set_grad_enabled(False)
f = torch.load("factors_r512.pt", map_location="cpu"); groups = {k: tuple(o["g"][1]) for k, o in f.items()}; st = sum((tok.encode(x) for x in json.load(open("docs3k.json"))[:60]), []); R = {}
for name, mk in {"full, fp32": lambda: Full(groups, torch.float32), "full, bf16": lambda: Full(groups, torch.bfloat16), "rank 512, fp32": lambda: s4.LowRank(f, 512, torch.float32).freeze(), "rank 512, bf16": lambda: s4.LowRank(f, 512).freeze(), "rank 256, bf16": lambda: s4.LowRank(f, 256).freeze(), "native 14B": lambda: None}.items():
    m = mk()
    if hasattr(m, "p"): m.p = {}
    for n in (1024, 8192, 32768):
        d, T = st[:n], []
        for _ in range(8):
            b.sync(); t = time.perf_counter(); c = prefill(t_m, d[:-1]) if m is None else b.build(t_m, m, src(d[:-1], 28, keep=False), n - 1, prefill(t_m, d[:1]), 40); step(t_m, c, d[-1:]); b.sync(); T.append(time.perf_counter() - t); del c
        R[f"{name}|{n}"] = T; print(f"{name:16s} {n:6d} {1e3*np.median(T[1:]):8.1f} ms", flush=True)
    del m; torch.cuda.empty_cache()
json.dump(R, open("ablate.json", "w")); print("ABLATE DONE")
