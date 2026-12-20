"""Stage 8: the two tests OneTriangle publishes for this exact pair (Qwen3-1.7B -> 14B), with the existing rank-512 map. No training.

Their figures (onetriangle.ai/blog/transfer-benchmarks, n=500, small / transfer / large): QuALITY 54.0 / 63.5 / 79.0, ARC 39.0 / 48.0 / 56.5.
Fixed before running. Main measure: share of the small-to-large gap closed, theirs 38% and 51%. "Ahead" = our 95% interval is entirely above theirs.
 QuALITY: every validation question. Article transferred, question read natively. Intervals resample articles.
 ARC: log-likelihood of each answer's text after "Question: ...\\nAnswer:", all but the last prompt token transferred. First 500 test items; all 1172 also reported.
Not head-to-head: their item choice, prompts and any native re-read are not fully published. python stage8.py [--tiny]
"""
import ast, json, re, time
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import kv14b as b, stage4 as s4
from kv14b import TINY, DEV, log, prefill, step, Source
NAT, SML, TR, CTL = "native 14B", "small 1.7B alone", "transfer", "14B, no passage"
RES, OUT = {}, "stage8_tiny.json" if TINY else "stage8.json"
def save(): json.dump(RES, open(OUT, "w"))

def parse(x):
    """'Question: q\\nA. ..\\nB. ..\\n' -> q, [answer texts]"""
    parts = re.split(r"(?:^|\n)[A-E]\. ", x["q"]); opts = [p.rstrip("\n") for p in parts[1:]]; assert len(opts) == x["n"], x
    return parts[0], opts
def gap(ok, grp, reps=10000):
    """Share of the small-to-large gap closed, with a 95% bootstrap interval over groups."""
    g = np.unique(grp, return_inverse=True)[1]; G = g.max() + 1; S, T, N = (np.bincount(g, np.array(ok[a], float), G) for a in (SML, TR, NAT))
    w = np.random.default_rng(0).multinomial(G, np.ones(G) / G, size=reps); s, t, n = w @ S, w @ T, w @ N; v = (n > s); r = (t - s)[v] / (n - s)[v]
    return (T.sum() - S.sum()) / max(N.sum() - S.sum(), 1e-9), *(np.percentile(r, [2.5, 97.5]) if v.any() else (np.nan, np.nan))
def report(name, ok, grp, theirs):
    n = len(ok[NAT]); m, lo, hi = gap(ok, grp); RES[name], RES[name + "|group"], RES[name + "|gap"] = ok, [int(x) for x in grp], [float(m), float(lo), float(hi)]; save()
    for a, v in ok.items(): log(f"  {name} {a:18s} {100*np.mean(v):5.1f}")
    log(f"  {name} gap closed {100*m:.0f}% (95% {100*lo:.0f} to {100*hi:.0f}), OneTriangle {theirs}%  n={n} groups={len(set(grp))}")

def main():
    if TINY:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B"); torch.manual_seed(0); mk = lambda L_, h: Qwen3ForCausalLM(Qwen3Config(vocab_size=152000, hidden_size=256, intermediate_size=64, num_hidden_layers=L_, num_attention_heads=h, num_key_value_heads=8, head_dim=128, rope_theta=b.THETA)).eval(); s_m, t_m = mk(4, 16), mk(5, 40)
        fac, r = {(t, w): dict(g=("kv", (0, 1)), A=(torch.randn(2048, 32), .02), B=(torch.randn(32, 1024), .05), b=torch.zeros(1024), b_in=torch.zeros(32), rx=1.0, ry=1.0) for t in range(5) for w in (0, 1)}, 32
    else:
        tok = AutoTokenizer.from_pretrained(b.TGT); ld = lambda n: AutoModelForCausalLM.from_pretrained(n, dtype=torch.bfloat16, device_map=DEV, attn_implementation="sdpa").eval(); s_m, t_m = ld(b.SRC), ld(b.TGT); fac, r = torch.load("factors_r512.pt", map_location="cpu"), 512
    torch.set_grad_enabled(False); mp, src, Ls, Lt = s4.LowRank(fac, r).freeze(), Source(s_m), len(s_m.model.layers), len(t_m.model.layers); mp.p = {}; log("loaded")
    def caches(p):
        s = src(p, Ls, keep=False); tr = b.build(t_m, mp, s, len(p), prefill(t_m, p[:1]), Lt); return {NAT: (t_m, prefill(t_m, p)), TR: (t_m, tr), SML: (s_m, s.c)}

    if not TINY:  # fail early if the longest article does not fit
        p = max((tok.encode("Passage: " + a + "\n\n") for a in {x["article"] for x in json.load(open("quality_all.json"))}), key=len); C = caches(p); log(f"longest article {len(p)} tokens, peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB"); del C
    ok = {}; A = json.load(open("stage7_data.json"))["arc_test"][:3 if TINY else None]
    for i, x in enumerate(A):
        if i % 200 == 0: log(f"scored ARC {i}/{len(A)}")
        q, opts = parse(x); t = tok.encode(q + "\nAnswer:")
        for a, (m, c) in caches(t[:-1]).items():
            v = []
            for o in opts: e = tok.encode(" " + o); lp = step(m, c, t[-1:] + e[:-1]).log_softmax(-1); v.append(float(lp[torch.arange(len(e)), torch.tensor(e)].sum())); c.crop(-len(e))
            ok.setdefault(a, []).append(int(int(np.argmax(v)) == x["gold"]))
    report("ARC first 500", {a: v[:500] for a, v in ok.items()}, list(range(min(500, len(A)))), 51); report("ARC all", ok, list(range(len(A))), 51)

    letters = torch.tensor([tok.encode(" " + x)[0] for x in "ABCD"], device=DEV); ok, grp, last, k = {}, [], None, -1
    Q = sorted(json.load(open("quality_all.json")), key=lambda x: x["article"])[:4 if TINY else None]
    for i, x in enumerate(Q):
        if i % 200 == 0: log(f"scored QuALITY {i}/{len(Q)}")
        if x["article"] != last: C = None; last = x["article"]; k += 1; p = tok.encode("Passage: " + last + "\n\n"); C = {**caches(p[:400] if TINY else p), CTL: (t_m, None)}
        o = ast.literal_eval(x["options"]) if isinstance(x["options"], str) else x["options"]; t = tok.encode(f"Question: {x['question']}\n" + "".join(f"{'ABCD'[j]}. {y}\n" for j, y in enumerate(o)) + "Answer:"); grp.append(k)
        for a, (m, c) in C.items():
            ok.setdefault(a, []).append(int(int(step(m, c, t)[-1][letters].argmax()) == int(x["answer"])))
            if c is not None: c.crop(-len(t))
    report("QuALITY all", ok, grp, 38); log("STAGE8 DONE")

if __name__ == "__main__":
    q, o = parse(dict(q="Question: Why?\nA. one\nB. two B. x\n", n=2)); assert q == "Question: Why?" and o == ["one", "two B. x"]
    f = {SML: [0, 0, 1, 0] * 50, TR: [0, 1, 1, 0] * 50, NAT: [1, 1, 1, 0] * 50}; assert abs(gap(f, range(200))[0] - .5) < 1e-9
    main()
