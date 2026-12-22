"""Fair picker test (Qwen3-0.6B -> 1.7B, Mac): is the big model's attention over TRANSFERRED memory a better passage picker than the small model's own?

Stage 9 compared a tuned picker (16 chosen heads, neutral question subtracted) with an untuned one, so the tuning could explain the gap.
Here both models get the same tuning on the same 24 made-up documents. Every picker chooses 1024 tokens; the 1.7B then reads only those.
Fixed before any score was seen:
 F1  share of the marked supporting paragraphs picked, MuSiQue 8K: "transferred, tuned" - "small, tuned"
 F2  QuALITY accuracy (first 4 questions of each article): the same difference
 The claim "transferred memory is the better index" needs both 95% intervals above 0.
 Also: "native, tuned" (the 1.7B's attention over its own memory: the ceiling), "small, SP" (stage 9's speculative prefill), keyword (stage 9), BM25, random.
Written MuSiQue answers were dropped after a 2-question smoke test, to save time: too noisy at n=200 to separate pickers.
 Mapped keys use "sphere" (manifold.py), chosen earlier on other data. +- is a 95% interval, over articles for QuALITY.
python picker.py smoke | run     (resumes from results/mac/picker.json)
"""
import ast, collections, json, math, os, random, re, sys, time
import numpy as np
import mlx.core as mx
import mlx_lm.models.qwen3 as q3
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from kvmap import SRC, TGT, L, H, D, prefill, kv, apply_map, build_cache, rope, sources
from recall import MAPS

SMOKE = sys.argv[1:] != ["run"]
BUD, W, NH, OUT = 1024, 32, 16, "/tmp/picker_smoke.json" if SMOKE else "results/mac/picker.json"
code = open("gpu/stage7.py").read(); exec(code[code.index("def norm("):code.index("def number(")] + code[code.index("PEOPLE ="):code.index("def stack(")])   # norm, hit, linked; stage7 itself needs torch

rec, plain = None, q3.scaled_dot_product_attention
def spy(q, k, v, cache, scale, mask, sinks=None):         # same output; when rec is set, also keeps attention from the new tokens to the first T positions
    if rec is not None:
        n, m = q.shape[2], k.shape[2]; s = (q.astype(mx.float32) @ mx.repeat(k, q.shape[1] // k.shape[1], 1).astype(mx.float32).swapaxes(-1, -2)) * scale
        s = mx.where(mx.arange(m)[None] > mx.arange(m - n, m)[:, None], -mx.inf, s); a = mx.softmax(s, -1)[0, :, :, :rec["T"]]
        rec["out"].append(a.mean(1) if rec["mean"] else a[:, -1].max(0)); mx.eval(rec["out"][-1])
    return plain(q, k, v, cache=cache, scale=scale, mask=mask, sinks=sinks)
q3.scaled_dot_product_attention = spy

def look(model, c, toks, T, mean=True):                   # attention to the document, then the cache goes back to where it was
    global rec
    n0 = c[0].offset; rec = dict(T=T, mean=mean, out=[]); z = model(mx.array(toks)[None], cache=c)[0, -1]; mx.eval(z); a = np.array(mx.stack(rec["out"])); rec = None; a[..., 0] = 0
    if mean:
        a /= a.sum(-1, keepdims=True) + 1e-9
        for x in c: x.offset = n0
    return a, int(z.argmax().item())
def chunk(a, w=W): return np.add.reduceat(a, np.arange(0, a.shape[-1], w), -1)
def best(score, T, w=W): return sorted(p for j in np.argsort(-score, kind="stable")[:BUD // w] for p in range(j * w, min((j + 1) * w, T)) if p)
def ci(d, g=None):
    d = np.array(d, float); g = np.arange(len(d)) if g is None else np.unique(g, return_inverse=True)[1]; e = np.bincount(g, d - d.mean()); G = len(e); return d.mean(), 1.96 * (G / max(G - 1, 1) * (e ** 2).sum()) ** .5 / len(d)

def main():
    src_m, tok = load(SRC); tgt_m, _ = load(TGT); z = mx.load(MAPS); maps = {(l, w): (z[f"{l}.{w}.W"], z[f"{l}.{w}.b"]) for l in range(L) for w in (0, 1)}
    gam = [tgt_m.model.layers[l].self_attn.k_norm.weight.astype(mx.float32) for l in range(L)]
    def sphere(x, l): y = x.reshape(-1, H, D); return (y / mx.sqrt(((y / gam[l]) ** 2).mean(-1, keepdims=True))).reshape(x.shape)
    def slow_mapped(sc, P): return build_cache(tgt_m, [(sphere(k, l), v) for l, (k, v) in enumerate(apply_map(maps, 4, kv(sc, len(P))))], prefill(tgt_m, P[:1]), len(P))
    def mapped(sc, P):                                    # the same, one layer at a time: gigabytes less memory at 8K
        c, nat, n = make_prompt_cache(tgt_m), prefill(tgt_m, P[:1]), len(P)
        for l, (x, y) in enumerate(zip(c, nat)):
            o = []
            for w in (0, 1):
                f = [(rope(sc[t].keys[:, :, :n].astype(mx.float32), inverse=True) if w == 0 else sc[t].values[:, :, :n].astype(mx.float32))[0].transpose(1, 0, 2).reshape(n, H * D) for t in sources(l)]
                a = mx.concatenate(f, 1) @ maps[l, w][0] + maps[l, w][1]; a = (sphere(a, l) if w == 0 else a).reshape(1, n, H, D).transpose(0, 2, 1, 3)
                a = (rope(a) if w == 0 else a).astype(mx.bfloat16); o.append(mx.concatenate([(y.keys if w == 0 else y.values)[:, :, :1], a[:, :, 1:]], 2))
            x.update_and_fetch(*o); mx.eval(x.keys, x.values)
        return c
    neutral = tok.encode("\n\nQuestion: What is this text about?\nAnswer:"); sep = tok.encode("\n...\n"); head = tok.encode("Relevant excerpts:\n")
    R = json.load(open(OUT)) if os.path.exists(OUT) and not SMOKE else {"musique": [], "quality": []}
    def save(): json.dump(R, open(OUT + ".tmp", "w")); os.replace(OUT + ".tmp", OUT)

    # ---- the same head choice for all three
    stream = sum((tok.encode(x) for x in json.load(open("gpu/docs3k.json"))[1040:1240]), []); models = {"small, tuned": src_m, "transferred, tuned": tgt_m, "native, tuned": tgt_m}
    if "heads" not in R:
        rng, M = random.Random(99), dict.fromkeys(models, 0)
        for _ in range(3 if SMOKE else 24):
            d, q, _, facts = linked(rng, tok, stream, 3000); T = len(d); Q = tok.encode("\n\n" + q); s = prefill(src_m, d); C = {"small, tuned": s, "transferred, tuned": mapped(s, d), "native, tuned": prefill(tgt_m, d)}
            for a, m in models.items():
                X = chunk(look(m, C[a], Q, T)[0] - look(m, C[a], neutral, T)[0])
                for f in facts: t = tok.encode(f); p = next(j for j in range(T) if d[j:j + len(t)] == t) + len(t) // 2; M[a] = M[a] + np.log1p((X > X[..., p // W, None]).sum(-1))
        R["heads"] = {a: [[int(i) for i in np.unravel_index(j, v.shape)] for j in np.argsort(v, axis=None, kind="stable")[:NH]] for a, v in M.items()}; R["head_rank"] = {a: float(np.sort(v, axis=None)[:NH].mean()) for a, v in M.items()}; save(); print("mean log-rank of the facts, 48 facts, best 16 heads (lower is better):", R["head_rank"], flush=True)
    sel = {a: tuple(np.array(h).T) for a, h in R["heads"].items()}

    # ---- pickers
    def lex(P, key, bm):
        ch = [P[i:i + 128] for i in range(0, len(P), 128)]; df = collections.Counter(t for x in ch for t in set(x)); k, N, av = set(key), len(ch), len(P) / len(ch)
        if not bm: return best(np.array([sum(math.log(1 + N / df[t]) for t in set(x) & k) for x in ch]), len(P), 128)
        return best(np.array([sum(math.log(1 + (N - df[t] + .5) / (df[t] + .5)) * f * 2.5 / (f + 1.5 * (.25 + .75 * len(x) / av)) for t, f in collections.Counter(x).items() if t in k) for x in ch]), len(P), 128)
    def sp(c, Q, T):
        n0 = c[0].offset; y = int(src_m(mx.array(Q)[None], cache=c)[0, -1].argmax().item()); a = 0
        for _ in range(8): x, y = look(src_m, c, [y], T, False); a = a + x.max(0)
        for x in c: x.offset = n0
        return best(chunk(np.convolve(a, np.ones(13), "same") / np.convolve(np.ones(T), np.ones(13), "same")), T)
    def open_doc(P):
        s = prefill(src_m, P); C = {"small, tuned": s, "transferred, tuned": mapped(s, P), "native, tuned": prefill(tgt_m, P)}; return C, {a: look(m, C[a], neutral, len(P))[0][sel[a]] for a, m in models.items()}
    def pick(P, C, B, Q, key):
        T = len(P); o = {a: best(chunk((look(m, C[a], Q, T)[0][sel[a]] - B[a]).mean(0)), T) for a, m in models.items()}; g = random.Random(T + len(Q))
        return o | {"small, SP": sp(C["small, tuned"], Q, T), "keyword": lex(P, key, 0), "BM25": lex(P, key, 1), "random": best(np.array([g.random() for _ in range(-(-T // W))]), T)}
    def text(P, pos):
        out, last = [], None
        for p in pos:
            if last is not None and p != last + 1: out += sep
            out.append(P[p]); last = p
        return head + out

    # ---- self-checks: spying changes nothing, and looking leaves the cache as it was
    P, Q = stream[:300], tok.encode(" The"); c = prefill(tgt_m, P); a = tgt_m(mx.array(Q)[None], cache=c)[0, -1]; mx.eval(a)
    for x in c: x.offset = 300
    A, _ = look(tgt_m, c, Q, 300); y = tgt_m(mx.array(Q)[None], cache=c)[0, -1]; assert mx.array_equal(a, y) and np.isfinite(A).all() and A.shape == (L, tgt_m.args.num_attention_heads, 300) and best(np.arange(10.), 320) == list(range(1, 320)), A.shape

    s = prefill(src_m, P); assert all(mx.array_equal(u.keys[:, :, :300], v.keys[:, :, :300]) and mx.array_equal(u.values[:, :, :300], v.values[:, :, :300]) for u, v in zip(mapped(s, P), slow_mapped(s, P))); c = s = None

    # ---- MuSiQue
    data = json.load(open("gpu/stage7_data.json"))["musique"][:2 if SMOKE else None]; t0 = time.time()
    for i, x in enumerate(data):
        if i < len(R["musique"]): continue
        e = tok._tokenizer(x["ctx"], return_offsets_mapping=True, add_special_tokens=False); P, off = e["input_ids"], np.array(e["offset_mapping"]); T = len(P); spans = []
        for g in x["gold"]: j = x["ctx"].find(g); assert j >= 0; spans.append(set(np.flatnonzero((off[:, 1] > j) & (off[:, 0] < j + len(g))).tolist()))
        q = f"Answer with a short phrase only.\nQuestion: {x['q']}\nAnswer:"; Q = tok.encode("\n\n" + q); C, B = open_doc(P); r = {"cover": {}, "tokens": T}
        for a, pos in pick(P, C, B, Q, tok.encode(" " + q)).items():
            s = set(pos); r["cover"][a] = float(np.mean([len(g & s) / len(g) for g in spans]))
        R["musique"].append(r); C = B = None; mx.clear_cache(); save()
        if i % 20 == 0 or SMOKE: print(f"MuSiQue {i+1}/{len(data)}  {time.time()-t0:.0f}s  peak {mx.get_peak_memory()/1e9:.1f} GB", flush=True)

    # ---- QuALITY
    by = collections.defaultdict(list); letters = mx.array([tok.encode(" " + x)[0] for x in "ABCD"]); t0 = time.time()
    for x in sorted(json.load(open("gpu/quality_all.json")), key=lambda x: x["article"]): by[x["article"]].append(x)
    arts = list(by.items())[:2 if SMOKE else None]
    for k, (art, xs) in enumerate(arts):
        if k < len(R["quality"]): continue
        P = tok.encode("Passage: " + art); C, B = open_doc(P); rows = []
        for x in xs[:4]:
            o = ast.literal_eval(x["options"]) if isinstance(x["options"], str) else x["options"]; q = f"Question: {x['question']}\n" + "".join(f"{'ABCD'[j]}. {y}\n" for j, y in enumerate(o)); Q = tok.encode("\n\n" + q + "Answer:")
            ans = lambda c, t: int(int(tgt_m(mx.array(t)[None], cache=c)[0, -1][letters].argmax().item()) == int(x["answer"])); r = {a: ans(make_prompt_cache(tgt_m), text(P, pos) + Q) for a, pos in pick(P, C, B, Q, tok.encode(q)).items()}
            r["no document"], r["reads everything"] = ans(make_prompt_cache(tgt_m), Q), ans(C["native, tuned"], Q); rows.append(r)
            for y in C["native, tuned"]: y.offset = len(P)
        R["quality"].append(rows); C = B = None; mx.clear_cache(); save()
        if k % 10 == 0 or SMOKE: print(f"QuALITY {k+1}/{len(arts)}  {time.time()-t0:.0f}s", flush=True)

    # ---- report
    qr, g = [r for rows in R["quality"] for r in rows], [k for k, rows in enumerate(R["quality"]) for _ in rows]
    for name, rows, grp in (("F1 supporting text picked, MuSiQue", [r["cover"] for r in R["musique"]], None), ("F2 answers, QuALITY", qr, g)):
        print(f"\n{name} (n={len(rows)})")
        for a in rows[0]: m, e = ci([r["transferred, tuned"] - r[a] for r in rows], grp); print(f"  {a:20s} {100*np.mean([r[a] for r in rows]):5.1f}   transferred tuned minus this {100*m:+5.1f} +- {100*e:.1f}")
        m, e = ci([r["small, tuned"] - r["small, SP"] for r in rows], grp); print(f"  what tuning alone adds (small tuned - SP) {100*m:+.1f} +- {100*e:.1f}")
    print(f"peak {mx.get_peak_memory()/1e9:.1f} GB\nPICKER DONE")

if __name__ == "__main__": main()
