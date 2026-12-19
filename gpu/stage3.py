"""RACE with only the passage transferred; the target reads question + options natively. Control: no passage at all."""
import json, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import kv14b as b
from kv14b import TINY, DEV, log, prefill, step, Source, Map, build

def main():
    if TINY:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B"); mk = lambda L_, h: Qwen3ForCausalLM(Qwen3Config(vocab_size=152000, hidden_size=256, intermediate_size=64, num_hidden_layers=L_, num_attention_heads=h, num_key_value_heads=8, head_dim=128, rope_theta=b.THETA)).eval()
        s_m, t_m = mk(4, 16), mk(5, 40); rnd = {(t, w): (("kv", (0, 1)), torch.randn(2048, 1024) / 50, None, torch.zeros(1024)) for t in range(5) for w in (0, 1)}; maps = {"ridge K=12": Map(4, rnd), "K=12 + KL training": Map(4, rnd)}
    else:
        tok = AutoTokenizer.from_pretrained(b.TGT); ld = lambda n: AutoModelForCausalLM.from_pretrained(n, dtype=torch.bfloat16, device_map=DEV, attn_implementation="sdpa").eval(); s_m, t_m = ld(b.SRC), ld(b.TGT)
        W = torch.load("s2maps.pt", map_location="cpu", mmap=True)[0][12]; T = torch.load("trained.pt", map_location=DEV)
        maps = {"ridge K=12": Map(28, {k: (g, A.to(DEV), None, c.to(DEV)) for k, (g, A, _, c) in W.items()}), "K=12 + KL training": Map(28, {k: (g, A, None, c) for k, (g, A, c) in T.items()})}
    src, Ls, Lt = Source(s_m), len(s_m.model.layers), len(t_m.model.layers)
    letters = torch.tensor([tok.encode(" " + x)[0] for x in "ABCDE"], device=DEV); exs = json.load(open("bench.json"))["RACE-high"][:3 if TINY else 500]; ok = {}
    for i, x in enumerate(exs):
        if i % 100 == 0: log(f"scored RACE split {i}/{len(exs)}")
        j = x["ctx"].rindex("Question: "); p, q = tok.encode(x["ctx"][:j]), tok.encode(x["ctx"][j:] + "Answer:")
        s, sink = src(p, Ls), prefill(t_m, p[:1])
        arms = {"native 14B": lambda: (t_m, prefill(t_m, p)), "small 1.7B alone": lambda: (s_m, prefill(s_m, p)), "14B, question only (no passage)": lambda: (t_m, None),
                **{k: (lambda m=m: (t_m, build(t_m, m, s, len(p), sink, Lt))) for k, m in maps.items()}}
        for a, f in arms.items(): m, c = f(); ok.setdefault(a, []).append(int(int(step(m, c, q)[-1][letters[:x["n"]]].argmax()) == x["gold"]))
    sml, ctl = np.array(ok["small 1.7B alone"], float), np.array(ok["14B, question only (no passage)"], float)
    ci = lambda d: f"{100*d.mean():+5.1f} +- {196*d.std(ddof=1)/len(d)**.5:.1f}"
    for a, v in ok.items(): v = np.array(v, float); log(f"  RACE-split {a:34s} acc {100*v.mean():5.1f}  vs 1.7B {ci(v-sml)}  vs no passage {ci(v-ctl)}")
    json.dump(ok, open("stage3_tiny.json" if TINY else "stage3.json", "w")); log("STAGE3 DONE")

if __name__ == "__main__": main()
