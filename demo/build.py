"""Fill demo/page.html with numbers from the result files -> demo/index.html. Usage: python demo/build.py [--stub]"""
import json, math, re, statistics as st, sys
from pathlib import Path
R = Path(__file__).resolve().parent.parent; S4, S2 = R / "gpu/s4", R / "gpu/s2"
d, s2 = json.loads((S4 / "stage4.json").read_text()), json.loads((S2 / "stage2.json").read_text())
med = lambda v: 1e3 * st.median(v[1:])
ttft = [dict(n=n, nat=med(t["native 14B"]), our=med(t["SVD 512 + retrain"]), sm=med(t["(1.7B prefill only)"])) for n in (1024, 2048, 4096, 8192, 16384, 32768) for t in [d[f"ttft_final|{n}"]]]
s8 = json.loads((R / "gpu/s7/stage8.json").read_text()); d["QuALITY all"], d["QuALITY all|group"] = {**s8["QuALITY all"], "SVD 512": s8["QuALITY all"]["transfer"]}, s8["QuALITY all|group"]
def acc(name, title, sub):
    A, g = d[name], d[name + "|group"]; m = lambda a: 100 * sum(A[a]) / len(A[a]); x = [a - b for a, b in zip(A["SVD 512"], A["small 1.7B alone"])]; mu = sum(x) / len(x)
    e = {}
    for i, k in enumerate(g): e[k] = e.get(k, 0) + x[i] - mu
    G = len(e); h = 196 * math.sqrt(G / (G - 1) * sum(v * v for v in e.values())) / len(x); return dict(t=title, s=sub, nat=m("native 14B"), our=m("SVD 512"), sm=m("small 1.7B alone"), d=f"{100*mu:.1f}", lo=f"{100*mu-h:.1f}", hi=f"{100*mu+h:.1f}", ctl=m("14B, no passage"))
a = [acc("RACE", "Short passages", "RACE, 500 exam questions"), acc("QuALITY all", "Long articles", "QuALITY, 2,086 questions on 115 articles")]
var = re.search(r"\{64:.*\}", (S4 / "compress.log").read_text()).group(0); var = eval(var, {"__builtins__": {}})
rec = [round(100 * st.mean(d[f"recall|{n}"]["SVD 512"])) for n in (8192, 16384)]
kl = [s2["val_kl"].get("4"), min(v for _, v in s2["train"])] if "train" in s2 else [s2["val_kl"]["4"], None]
if "--stub" in sys.argv: demo, abl = [dict(question="Stand-in question?", reference="stand-in", tokens=6000, arms={k: dict(text="Stand-in text for layout only. " * 5, pieces=["Stand-in ", "text "] * 10, t=[x + i * .04 for i in range(20)]) for k, x in (("native 14B", .95), ("transfer", .33), ("small 1.7B alone", .17))})], None
else:
    demo = json.loads((S4 / "stage5.json").read_text())["demo"]; b = json.loads((S4 / "ablate.json").read_text()); v = lambda k: med(b[k + "|8192"])
    abl = [["Large model reads it all", v("native 14B"), 0, 1], ["Full translator, 32-bit", v("full, fp32"), 0, 0], ["Full translator, 16-bit", v("full, bf16"), 0, 0], ["SVD translator, 32-bit", v("rank 512, fp32"), 0, 0], ["SVD translator, 16-bit", v("rank 512, bf16"), 1, 0]]
low = (R / 'results/mac/lowrank.log').read_text(); code = lambda k: round(100 * float(re.search(rf'^{k}\s+[\d.]+\s+[\d.]+\s+([\d.]+)', low, re.M).group(1)))
svc = [['Biggest numbers (ordinary SVD)', code('svd r=256')], ['What matters on real text (ours)', code('data r=256')], ['Full version, over 3 times the size', code('full')]]
D = dict(ttft=ttft, acc=a, ctl=a[1]["ctl"], rec=rec, kl=kl, ranks=list(var), vk=[v[0] for v in var.values()], vv=[v[1] for v in var.values()], demo=demo, abl=abl, start=min(10, len(demo) - 1), svc=svc)
q5 = json.loads((S4 / 'stage5.json').read_text())['QuALITY']; pct = lambda k: f'{100 * st.mean(q5[k]):.1f}'
p = (R / "demo/page.html").read_text().replace("/*DATA*/null", json.dumps(D).replace("<", "\\u003c")).replace("<!--X32-->", f"{ttft[-1]['nat']/ttft[-1]['our']:.1f}").replace("<!--NDEMO-->", str(len(demo))).replace("<!--EX-->", pct("14B, excerpts only")).replace("<!--OU-->", pct("transfer"))
(R / "demo/index.html").write_text(p); print("built", len(p), "kl", kl, "rec", rec, "abl", abl); print([{k: v for k, v in x.items()} for x in a])
