"""Stage 5: where is accuracy lost on long articles, what cheaply recovers it, and recordings of real answers for a demo.

Arms were fixed before looking at any scores. "diag" arms need the native 14B cache, so they explain the gap but are not usable.
Uses the rank-512 map WITHOUT retraining (maps/factors_r512.pt): retraining gave no clear gain in stage 4.
"""
import ast, collections, json, math, re, time
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
import kv14b as b, stage4 as s4
from kv14b import TINY, DEV, log, prefill, step, Source, kvs, content
RES, OUT = {}, "stage5_tiny.json" if TINY else "stage5.json"
def save(): json.dump(RES, open(OUT, "w"))

def mix(ck, cv, Lt):
    c = DynamicCache()
    for l in range(Lt): c.update(kvs(ck, l)[0].clone(), kvs(cv, l)[1].clone(), l)
    return c
def excerpts(p, q, k=4, w=128):                         # the k passage chunks sharing the most (idf-weighted) tokens with the question
    ch = [p[i:i + w] for i in range(0, len(p), w)]; df = collections.Counter(t for c in ch for t in set(c)); Q = set(q)
    s = [sum(math.log(1 + len(ch) / df[t]) for t in set(c) & Q) for c in ch]; return sum((ch[i] for i in sorted(sorted(range(len(ch)), key=lambda i: -s[i])[:k])), [])

def main():
    if TINY:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B"); mk = lambda L_, h: Qwen3ForCausalLM(Qwen3Config(vocab_size=152000, hidden_size=256, intermediate_size=64, num_hidden_layers=L_, num_attention_heads=h, num_key_value_heads=8, head_dim=128, rope_theta=b.THETA)).eval()
        s_m, t_m = mk(4, 16), mk(5, 40); f = {(t, w): dict(g=("kv", (0, 1)), A=(torch.randn(2048, 32), .02), B=(torch.randn(32, 1024), .05), b=torch.zeros(1024), b_in=torch.zeros(32), rx=1.0, ry=1.0) for t in range(5) for w in (0, 1)}
    else:
        tok = AutoTokenizer.from_pretrained(b.TGT); ld = lambda n: AutoModelForCausalLM.from_pretrained(n, dtype=torch.bfloat16, device_map=DEV, attn_implementation="sdpa").eval(); s_m, t_m = ld(b.SRC), ld(b.TGT); f = torch.load("factors_r512.pt", map_location="cpu")
    torch.set_grad_enabled(False); mp, src, Ls, Lt = s4.LowRank(f, 32 if TINY else 512).freeze(), Source(s_m), len(s_m.model.layers), len(t_m.model.layers); cut = 1500 if TINY else 10**9; T5 = 64 if TINY else 512
    mapped = lambda p: b.build(t_m, mp, src(p, Ls, keep=False), len(p), prefill(t_m, p[:1]), Lt)
    def tail(p): c = mapped(p[:-T5]); step(t_m, c, p[-T5:]); return c
    qual = [("Passage: " + x["article"][:cut] + "\n\n", f"Question: {x['question']}\n" + "".join(f"{'ABCD'[i]}. {o}\n" for i, o in enumerate(ast.literal_eval(x["options"]) if isinstance(x["options"], str) else x["options"])), int(x["answer"]), x) for x in json.load(open("quality.json"))]
    letters = torch.tensor([tok.encode(" " + x)[0] for x in "ABCD"], device=DEV); ok, grp, last = {}, [], None; head = tok.encode("Relevant excerpts from the passage:\n")
    log("loaded")
    for i, (p, q, gold, _) in enumerate(qual[:4] if TINY else qual):
        if i % 60 == 0: log(f"scored {i}/{len(qual)}")
        if p != last:
            C = None; P, last = tok.encode(p), p; nat, mpd = prefill(t_m, P), mapped(P)
            C = {"native 14B": (t_m, nat), "small 1.7B alone": (s_m, prefill(s_m, P)), "transfer": (t_m, mpd), "transfer + last 512 native": (t_m, tail(P)), "diag: mapped K, native V": (t_m, mix(mpd, nat, Lt)), "diag: native K, mapped V": (t_m, mix(nat, mpd, Lt))}
        grp.append(hash(p)); t = tok.encode(q + "Answer:"); ex = head + excerpts(P, tok.encode(q)) + tok.encode("\n\n") + t; lp = {}
        def run(a, m, c, t):
            lp[a] = step(m, c, t)[-1][letters].log_softmax(-1)
            if c is not None: c.crop(-len(t))
        for a, (m, c) in C.items(): run(a, m, c, t)
        run("14B, no passage", t_m, None, t); run("14B, excerpts only", t_m, None, ex); run("transfer + excerpts", t_m, mpd, ex); run("1.7B + excerpts", *C["small 1.7B alone"], ex)
        lp["transfer + 1.7B vote"] = lp["transfer"] + lp["small 1.7B alone"]; lp["no passage + 1.7B vote"] = lp["14B, no passage"] + lp["small 1.7B alone"]
        for a, v in lp.items(): ok.setdefault(a, []).append(int(int(v.argmax()) == gold))
    g = np.unique(grp, return_inverse=True)[1]; A = {a: np.array(v, float) for a, v in ok.items()}; RES["QuALITY"], RES["group"] = ok, g.tolist(); save()
    def ci(d): e = np.bincount(g, d - d.mean()); G = len(e); return f"{100*d.mean():+5.1f} +- {196*(G/max(G-1,1)*(e**2).sum())**.5/len(d):.1f}"
    for a, v in A.items(): log(f"  QuALITY {a:28s} acc {100*v.mean():5.1f}  vs transfer {ci(v-A['transfer'])}  vs 1.7B {ci(v-A['small 1.7B alone'])}  vs 14B {ci(v-A['native 14B'])}")
    C = nat = mpd = None; st = sum((tok.encode(x["article"][:cut]) for *_, x in qual[:9:3]), [])
    for n in ((200,) if TINY else (2048, 8192)):
        d, T = st[:n], {}
        for rep in range(2 if TINY else 6):
            for a, fn in {"native 14B": lambda: step(t_m, prefill(t_m, d[:-1]), d[-1:]), "transfer": lambda: step(t_m, mapped(d[:-1]), d[-1:]), "transfer + last 512 native": lambda: step(t_m, mapped(d[:-T5]), d[-T5:]), "transfer + excerpts": lambda: step(t_m, mapped(d[:-1]), (d[:T5] + d[-1:]))}.items(): b.sync(); t0 = time.perf_counter(); fn(); b.sync(); T.setdefault(a, []).append(time.perf_counter() - t0)
        RES[f"ttft|{n}"] = T; m = {a: float(np.median(v[1:])) for a, v in T.items()}
        for a, v in m.items(): log(f"  TTFT {n} {a:28s} {1e3*v:8.1f} ms {m['native 14B']/v:.2f}x")
    save(); log("recording answers: first question of the first 12 articles, all kept"); seen, RES["demo"] = set(), []
    for p, q, gold, x in qual:
        if p in seen or len(seen) >= (1 if TINY else 12): continue
        seen.add(p); P = tok.encode("<|im_start|>user\nRead this story, then answer the question at the end.\n\n" + x["article"][:cut]); Q = tok.encode(f"\n\nQuestion: {x['question']}\nAnswer in one or two sentences. /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        opts = ast.literal_eval(x["options"]) if isinstance(x["options"], str) else x["options"]; rec = dict(title=x["article"][:80], question=x["question"], reference=opts[gold], tokens=len(P), arms={})
        for a, (m, fn) in {"native 14B": (t_m, lambda: prefill(t_m, P)), "transfer": (t_m, lambda: mapped(P)), "small 1.7B alone": (s_m, lambda: prefill(s_m, P))}.items():
            fn(); b.sync(); t0 = time.perf_counter(); c, nxt, out, ts = fn(), Q, [], []
            for _ in range(8 if TINY else 110):
                nxt = [int(step(m, c, nxt)[-1].argmax())]; ts.append(round(time.perf_counter() - t0, 4))
                if nxt[0] in (tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>")): break
                out += nxt
            rec["arms"][a] = dict(text=tok.decode(out), pieces=[tok.decode([o]) for o in out], t=ts); c = None
        RES["demo"].append(rec); save(); log(f"  {rec['question'][:60]} | ttft " + ", ".join(f"{a} {v['t'][0]:.2f}s" for a, v in rec["arms"].items()))
    log("STAGE5 DONE")
if __name__ == "__main__": main()
