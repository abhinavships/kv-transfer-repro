"""Stage 6: ordinary vs data-aware SVD of the TRAINED 14B map, on real tasks. NOT RUN YET.

Needs maps from compress_local.py (factors_r512.pt) and svd_compare.py (factors_plain_r512.pt), an 80GB GPU, about 1 hour.
Fixed before running: rank 256 is the main comparison; the claim is a data-aware win on RACE (95% CI above 0) and on codes at 8K.
"""
import json, random
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import kv14b as b, stage2 as s2, stage4 as s4
from kv14b import TINY, DEV, log, prefill, step, greedy, found, Source
RES = {}
def save(): json.dump(RES, open("stage6_tiny.json" if TINY else "stage6.json", "w"))

def main():
    torch.set_grad_enabled(False)
    if TINY:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B"); mk = lambda L_, h: Qwen3ForCausalLM(Qwen3Config(vocab_size=152000, hidden_size=256, intermediate_size=64, num_hidden_layers=L_, num_attention_heads=h, num_key_value_heads=8, head_dim=128, rope_theta=b.THETA)).eval(); s_m, t_m = mk(4, 16), mk(5, 40)
        fk = lambda: {(t, w): dict(g=("kv", (0, 1)), A=(torch.randn(2048, 64), .02), B=(torch.randn(64, 1024), .05), b=torch.zeros(1024), b_in=torch.zeros(64), rx=1.0, ry=1.0) for t in range(5) for w in (0, 1)}; F, ranks = {"ordinary": fk(), "data-aware": fk()}, (32, 64)
    else:
        tok = AutoTokenizer.from_pretrained(b.TGT); ld = lambda n: AutoModelForCausalLM.from_pretrained(n, dtype=torch.bfloat16, device_map=DEV, attn_implementation="sdpa").eval(); s_m, t_m = ld(b.SRC), ld(b.TGT); F, ranks = {k: torch.load(f, map_location="cpu") for k, f in (("ordinary", "factors_plain_r512.pt"), ("data-aware", "factors_r512.pt"))}, (128, 256, 512)
    src, Ls, Lt = Source(s_m), len(s_m.model.layers), len(t_m.model.layers); maps = {f"{k} {r}": s4.LowRank(f, r).freeze() for k, f in F.items() for r in ranks}
    for m in maps.values(): m.p = {}
    docs = [d for d in (tok.encode(x)[:s2.LEN] for x in json.load(open("docs3k.json"))) if len(d) == s2.LEN]; held, val = (docs[6:12], docs[12:14]) if TINY else (docs[500:1000], docs[1010:1034])
    RES["kl"] = {a: float(np.mean([s2.kl(m, src, t_m, d, int(s2.LEN * .75), Ls, Lt).item() for d in val])) for a, m in maps.items()}; save(); [log(f"  KL {a:15s} {v:.4f}") for a, v in RES["kl"].items()]
    letters = torch.tensor([tok.encode(" " + x)[0] for x in "ABCDE"], device=DEV); ok, grp, last, C = {}, [], None, None
    for i, x in enumerate(json.load(open("bench.json"))["RACE-high"][:3 if TINY else 500]):
        j = x["ctx"].rindex("Question: "); p, t = x["ctx"][:j], tok.encode(x["ctx"][j:] + "Answer:")
        if p != last: last, P = p, tok.encode(p); s, sink = src(P, Ls, keep=False), prefill(t_m, P[:1]); C = {a: b.build(t_m, m, s, len(P), sink, Lt) for a, m in maps.items()}
        grp.append(hash(p))
        for a, c in C.items(): ok.setdefault(a, []).append(int(int(step(t_m, c, t)[-1][letters[:x["n"]]].argmax()) == x["gold"])); c.crop(-len(t))
        if i % 100 == 0: log(f"scored RACE {i}")
    g = np.unique(grp, return_inverse=True)[1]; RES["RACE"], RES["group"] = ok, g.tolist(); save()
    def ci(d): e = np.bincount(g, d - d.mean()); G = len(e); return f"{100*d.mean():+.1f} +- {196*(G/max(G-1,1)*(e**2).sum())**.5/len(d):.1f}"
    for r in ranks: p, q = (np.array(ok[f"{k} {r}"], float) for k in ("ordinary", "data-aware")); log(f"  RACE rank {r}: ordinary {100*p.mean():.1f}  data-aware {100*q.mean():.1f}  difference {ci(q-p)}")
    C, rng, hs, n = None, random.Random(7), sum(held, []), 128 if TINY else 8192; hit = {a: [] for a in maps}
    for _ in range(1 if TINY else 50):
        ans = "".join(rng.choices("0123456789", k=5)); stem = f" The secret code for the {rng.choice(['Lisbon', 'Oslo', 'Denver', 'Cairo', 'Madrid', 'Boston'])} office is"; o, at = rng.randrange(len(hs) - n), rng.randrange(20 if TINY else 50, int(n * (.7 if TINY else .9))); d = hs[o:o + n]
        t = (d[:at] + tok.encode(f"{stem} {ans}.") + d[at:])[:n]; q = tok.encode("\n\nReminder:" + stem); s, sink = src(t, Ls, keep=False), prefill(t_m, t[:1])
        for a, m in maps.items(): hit[a].append(int(found(ans, tok.decode(greedy(t_m, b.build(t_m, m, s, n, sink, Lt), q, 12)))))
    RES["codes8k"] = hit; save(); [log(f"  codes@{n} {a:15s} {np.mean(v):.2f}") for a, v in hit.items()]; log("STAGE6 DONE")
if __name__ == "__main__": main()
