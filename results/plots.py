"""Draw the README charts from the result files. Usage: pip install matplotlib && python results/plots.py"""
import json, re, statistics as st
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parent.parent; OUT = R / "results/charts"; OUT.mkdir(exist_ok=True)
J = lambda p: json.loads((R / p).read_text()); s4, s2, ab = J("gpu/s4/stage4.json"), J("gpu/s2/stage2.json"), J("gpu/s4/ablate.json"); s8 = J("gpu/s7/stage8.json")
INK, BIG, SM, MUTE, LINE, PALE = "#1d1d1f", "#0071e3", "#d9660a", "#5f5f66", "#e3e3e8", "#b9b9c2"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": PALE, "axes.labelcolor": MUTE, "xtick.color": INK, "ytick.color": MUTE, "ytick.major.size": 0, "xtick.major.size": 0, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.grid.axis": "y", "grid.color": LINE, "axes.axisbelow": True, "legend.frameon": False})
pct = lambda v: 100 * sum(v) / len(v); med = lambda v: st.median(v[1:])
def wilson(v): n, p, z = len(v), sum(v) / len(v), 1.96; c, h = (p + z*z/2/n) / (1 + z*z/n), z * (p*(1-p)/n + z*z/4/n/n) ** .5 / (1 + z*z/n); return 100 * max(0, p - c + h), 100 * max(0, c + h - p)
def save(f, n): f.savefig(OUT / n, dpi=180, bbox_inches="tight", facecolor="white", pad_inches=.2); plt.close(f)

# 1. quality by benchmark
f, (a, c) = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, gridspec_kw={"width_ratios": [2, 3], "wspace": .06})
def bars(ax, i, vals, ctl=None):
    for j, (v, col) in enumerate(zip(vals, (SM, INK, BIG))): ax.bar(i + (j - 1) * .27, v, .25, color=col); ax.text(i + (j - 1) * .27, v + 1.2, f"{v:.0f}", ha="center", color=INK, fontweight="bold")
    if ctl: ax.plot([i - .43, i + .43], [ctl] * 2, "--", color=PALE, lw=2); ax.plot([i - .43, i + .43], [ctl] * 2, "--", color=MUTE, lw=1.2)
for i, (k, n) in enumerate(((s4["RACE"], "SVD 512"), (s8["QuALITY all"], "transfer"))): bars(a, i, [pct(k[x]) for x in ("small 1.7B alone", n, "native 14B")], pct(k["14B, no passage"]))
for i, k in enumerate(("ARC-Challenge", "RACE-high", "HellaSwag")): d = s2[f"main|acc|{k}"]; bars(c, i, [pct(d[x]) for x in ("small 1.7B alone", "K=12 + KL training", "native 14B")])
a.set_xticks([0, 1], ["RACE-high\nn=500", "QuALITY (long articles)\nn=2,086"]); c.set_xticks([0, 1, 2], [f"{k}\nn=500" for k in ("ARC-Challenge", "RACE-high", "HellaSwag")])
a.set_title("Only the passage transferred"); c.set_title("Everything transferred, question included (harder)"); a.set_ylim(0, 104); a.set_ylabel("accuracy, %"); [x.grid(axis="y") for x in (a, c)]
f.legend([plt.Rectangle((0, 0), 1, 1, color=x) for x in (SM, INK, BIG)] + [plt.Line2D([], [], ls="--", color=MUTE)], ["1.7B alone", "transfer (1.7B reads, 14B answers)", "14B alone", "14B without the passage"], loc="upper center", ncol=4, bbox_to_anchor=(.5, 1.06)); save(f, "quality.png")

# 2. time to first token by context
f, a = plt.subplots(figsize=(12, 4.4)); N = (1024, 2048, 4096, 8192, 16384, 32768)
for i, n in enumerate(N):
    t = s4[f"ttft_final|{n}"]; nat, our, sm = med(t["native 14B"]), med(t["SVD 512 + retrain"]), med(t["(1.7B prefill only)"])
    a.bar(i - .2, nat, .37, color=BIG); a.bar(i + .2, sm, .37, color=SM); a.bar(i + .2, our - sm, .37, bottom=sm, color=INK, edgecolor="white", linewidth=1); F = lambda v: f"{v:.2f}s"
    a.text(i - .2, nat + .1, F(nat), ha="center"); a.text(i + .2, our + .1, F(our), ha="center"); a.text(i, nat + .62, f"{nat/our:.1f}x", ha="center", fontweight="bold", fontsize=15)
a.set_xticks(range(6), [f"{n//1024}K" for n in N]); a.set_xlabel("context length, tokens"); a.set_ylabel("time to first token, seconds"); a.set_ylim(0, 8.4); a.grid(axis="y")
a.legend([plt.Rectangle((0, 0), 1, 1, color=x) for x in (BIG, SM, INK)], ["14B reads it natively", "transfer: 1.7B reads", "transfer: rank-512 map + first token"], loc="upper left"); save(f, "latency.png")

# 3. exact recall by context
f, a = plt.subplots(figsize=(12, 4.4)); r2 = lambda k: {n: s2[f"main|recall|{n}"][k]["codes"] for n in (1024, 4096, 8192)}; r4 = {n: s4[f"recall|{n}"]["SVD 512"] for n in (8192, 16384)}; X = {1024: 0, 4096: 2, 8192: 3, 16384: 4}
for d, col, ls, lab, dx, at, dy in ((r2("ridge K=4"), PALE, "-", "4 source layers, no training", 0, 1024, 5), (r2("ridge K=12"), MUTE, "-", "12 source layers, no training", 0, 1024, 7), (r2("K=12 + KL training"), SM, "-", "12 layers + training (full map)", -.03, 1024, -9), (r4, INK, "-", "same map, SVD to rank 512", .03, 16384, -20)):
    x, y = [X[n] + dx for n in d], [pct(v) for v in d.values()]; e = list(zip(*[wilson(v) for v in d.values()])); a.errorbar(x, y, yerr=e, color=col, ls=ls, lw=2.4, marker="o", ms=8, mec="white", mew=1.5, elinewidth=1, capsize=3); a.text(X[at] + (.06 if at == 1024 else -.06), pct(d[at]) + dy, lab, color=INK, ha="left" if at == 1024 else "right", fontweight="bold" if col == INK else None)
a.set_xticks(range(5), ["1K", "2K", "4K", "8K", "16K"]); a.set_xlim(-.2, 4.2); a.set_ylim(-4, 108); a.set_xlabel("context length, tokens"); a.set_ylabel("5-digit codes found, %"); a.grid(axis="y"); save(f, "recall.png")

# 4. SVD: what you keep matters
rows = [l.split() for l in (R / "results/mac/lowrank.log").read_text().splitlines() if re.match(r"(svd|data) r=", l)]; full = next(l.split() for l in (R / "results/mac/lowrank.log").read_text().splitlines() if l.startswith("full"))
f, (a, c) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"wspace": .22})
for k, col, lab in (("svd", PALE, "ordinary SVD: keeps the map's biggest weights"), ("data", INK, "data-aware SVD: keeps what matters on real text")): q = [(int(r[1][2:]), 100 * float(r[4])) for r in rows if r[0] == k]; a.plot(range(len(q)), [v for _, v in q], color=col, lw=2.6, marker="o", ms=8, mec="white", mew=1.5, label=lab)
a.axhline(100 * float(full[3]), ls="--", color=MUTE, lw=1.3); a.text(-.1, 100 * float(full[3]) + 2, f"full map, {float(full[3]):.0%}", color=MUTE); a.text(2.95, 91, "88%", ha="right", fontweight="bold", fontsize=15); a.text(2.95, 5, "0%", ha="right", fontweight="bold", fontsize=15, color=MUTE)
a.set_xticks(range(5), [32, 64, 128, 256, 512]); a.set_ylim(-3, 112); a.set_xlabel("rank kept, out of 1,024"); a.set_ylabel("5-digit codes found, %"); a.set_title("0.6B → 1.7B: same size, very different result"); a.legend(loc="upper center", bbox_to_anchor=(.5, -.17)); a.grid(axis="y")
v = {int(m[1]): float(m[2]) for m in re.finditer(r"val KL rank (\d+) bf16: ([\d.]+)", (R / "gpu/s4/run.log").read_text())}; fk = min(x for _, x in s2["train"]); sz = lambda r: 80 * (12288 + 1024) * r / 1e9
P = sorted((sz(r), k, f"rank {r}") for r, k in v.items()) + [(80 * 12288 * 1024 / 1e9, fk, "full map")]; c.plot([p[0] for p in P], [p[1] for p in P], color=INK, lw=2.6, marker="o", ms=8, mec="white", mew=1.5)
for x, y, t in P: c.text(x + (.015 if t != "rank 512" else 0), y + (.006 if t != "rank 512" else -.016), t, fontweight="bold" if t == "rank 512" else None)
c.set_ylim(0, .21); c.set_xlim(0, 1.15); c.set_xlabel("numbers in the map, billions"); c.set_ylabel("error (KL), lower is better"); c.set_title("1.7B → 14B: nearly half the size, small cost"); c.grid(axis="y"); save(f, "svd.png")

# 5. where the speed came from
f, a = plt.subplots(figsize=(12, 3.2)); B = [("14B reads it natively", "native 14B", BIG), ("full map, 32-bit", "full, fp32", PALE), ("SVD rank 512, 32-bit", "rank 512, fp32", PALE), ("full map, 16-bit", "full, bf16", PALE), ("SVD rank 512, 16-bit", "rank 512, bf16", INK)]; nat = med(ab["native 14B|8192"])
for i, (t, k, col) in enumerate(B): m = med(ab[k + "|8192"]); a.barh(-i, 1e3 * m, .62, color=col); a.text(1e3 * m + 12, -i, f"{1e3*m:.0f} ms   {nat/m:.2f}x", va="center", fontweight="bold")
a.set_yticks([-i for i in range(5)], [b[0] for b in B]); a.tick_params(axis="y", colors=INK); a.set_xlim(0, 1600); a.set_xlabel("time to first token at 8K tokens, ms"); save(f, "speed_breakdown.png"); print("ok", sorted(p.name for p in OUT.iterdir()), v, fk)

# 6. same pair as OneTriangle (their published figures, n=500 per test)
f, ax = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, gridspec_kw={"wspace": .06}); K = ("small 1.7B alone", "transfer", "native 14B")
for a, t, them, k in ((ax[0], "QuALITY (long articles)", (54, 63.5, 79), "QuALITY all"), (ax[1], "ARC-Challenge (short questions)", (39, 48, 56.5), "ARC first 500")):
    us = [pct(s8[k][x]) for x in K]; n = len(s8[k][K[0]]); m, lo, hi = (100 * x for x in s8[k + "|gap"]); a.set_title(t); a.set_ylim(0, 100); a.grid(axis="y")
    for i, v in enumerate((them, us)):
        for j, (y, col) in enumerate(zip(v, (SM, INK, BIG))): a.bar(i + (j - 1) * .27, y, .25, color=col); a.text(i + (j - 1) * .27, y + 1.2, f"{y:.1f}", ha="center", color=INK)
    g = 100 * (them[1] - them[0]) / (them[2] - them[0]); a.set_xticks([0, 1], [f"OneTriangle, published, n=500\ngap closed {g:.0f}%", f"this repo, n={n:,}\ngap closed {m:.0f}%\n(95% interval {lo:.0f} to {hi:.0f})"])
ax[0].set_ylabel("accuracy, %"); f.legend([plt.Rectangle((0, 0), 1, 1, color=x) for x in (SM, INK, BIG)], ["1.7B alone", "transfer (1.7B reads, 14B answers)", "14B alone"], loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.06)); save(f, "onetriangle.png")
