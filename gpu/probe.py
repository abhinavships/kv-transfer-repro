"""Speed and memory probe with random factors of the real shape (timing does not depend on the values)."""
import json, time, numpy as np, torch, kv14b as b, stage4 as s4, stage2 as s2
from kv14b import DEV, prefill, step, Source
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(b.TGT); ld = lambda n: AutoModelForCausalLM.from_pretrained(n, dtype=torch.bfloat16, device_map=DEV, attn_implementation="sdpa").eval().requires_grad_(False); s_m, t_m = ld(b.SRC), ld(b.TGT); src = Source(s_m)
st = sum((tok.encode(x) for x in json.load(open("docs3k.json"))[:40]), [])
def fac(K, r):
    near = lambda t: sorted(range(28), key=lambda i: abs(i - t * 27 / 39))[:K]
    return {(t, w): dict(g=("kv", tuple(near(t))), A=(torch.randn(K * 1024, r), .02), B=(torch.randn(r, 1024), .05), b=torch.zeros(1024), b_in=torch.zeros(r), rx=1.0, ry=1.0) for t in range(40) for w in (0, 1)}
def med(f, n=5):
    T = []
    for _ in range(n): b.sync(); t = time.perf_counter(); f(); b.sync(); T.append(time.perf_counter() - t)
    return 1e3 * float(np.median(T[1:]))
with torch.no_grad():
    for n in (1024, 8192, 32768):
        d = st[:n]; nat = med(lambda: step(t_m, prefill(t_m, d[:-1]), d[-1:])); sm = med(lambda: src(d[:-1], 28, keep=False)); print(f"{n}: native {nat:.0f} ms, 1.7B prefill {sm:.0f} ms (ceiling {nat/sm:.2f}x)", flush=True)
        for K, r in ((12, 512), (12, 256), (12, 128), (8, 256), (4, 256)):
            m = s4.LowRank(fac(K, r), r).freeze(); v = med(lambda: step(t_m, b.build(t_m, m, src(d[:-1], 28, keep=False), n - 1, prefill(t_m, d[:1]), 40), d[-1:])); print(f"   K={K} r={r}: {v:.0f} ms {nat/v:.2f}x", flush=True)
m = s4.LowRank(fac(12, 256), 256); [x.requires_grad_(True) for x in m.params()]; torch.cuda.reset_peak_memory_stats(); t = time.time()
with torch.enable_grad(): s2.kl(m, src, t_m, st[:6144 + 193], 6144, 28, 40).backward()
print(f"train sample at 6144: {time.time()-t:.1f}s, peak {torch.cuda.max_memory_allocated()/1e9:.0f} GB, grads ok {all(x.grad is not None for x in m.params())}\nPROBE DONE")
