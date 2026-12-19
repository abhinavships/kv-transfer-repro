"""Benchmarks in the style of OneTriangle / arXiv 2608.03893: TTFT vs context, accuracy retention, recall vs context."""
import json, random, sys
import numpy as np
import mlx.core as mx
from mlx_lm.models.cache import trim_prompt_cache
import early_exit as ee
from kvmap import L, N_CAL, prefill, build_cache
from recall import PLACES, WORDS, greedy, found

SMOKE = "--smoke" in sys.argv
RES = {}
def save(): json.dump(RES, open("data/bench_smoke.json" if SMOKE else "data/bench_results.json", "w"), indent=1)

def main():
    src_m, tgt_m, tok, docs, full, late = ee.setup()
    cal, held = docs[:30], docs[N_CAL:]
    e21 = ee.Maps(full, late, 21); st = ee.output_stats(e21, src_m, cal[:3] if SMOKE else cal); met = ee.read_metric(tgt_m, docs[:2 if SMOKE else 10])
    maps = {"transfer, full": ee.Maps(full, late, L), "transfer, 21/28 layers": e21,
            "transfer, 21/28 + SVD 512": ee.compress(e21, st, 512, met), "transfer, 21/28 + SVD K512/V256": ee.compress(e21, st, (512, 256), met)}
    def cached(f): return lambda t: (tgt_m, build_cache(tgt_m, f(src_m, t), prefill(tgt_m, t[:1]), len(t)))
    arms = {"native 1.7B": lambda t: (tgt_m, prefill(tgt_m, t)), "small 0.6B alone": lambda t: (src_m, prefill(src_m, t)), **{k: cached(f) for k, f in maps.items()}}

    print("PART 1: TTFT", flush=True)
    ee.latency(maps, src_m, tgt_m, sum(docs, []), ctxs=(1024,) if SMOKE else (1024, 2048, 4096, 8192, 16384), reps=2 if SMOKE else 4)

    print("\nPART 2: accuracy (question/context transferred; last token and answer read natively)", flush=True)
    letters = [tok.encode(" " + c)[0] for c in "ABCDE"]
    def answer(model, cache, ex, t):
        if "endings" not in ex:
            z = model(mx.array(tok.encode("Answer:"))[None], cache=cache)[0, -1]
            return int(z[mx.array(letters[:ex["n"]])].argmax().item())
        s = []
        for e in ex["endings"]:
            e = tok.encode(" " + e); z = model(mx.array(t[-1:] + e[:-1])[None], cache=cache)[0].astype(mx.float32)
            z = z - mx.logsumexp(z, -1, keepdims=True); s.append(mx.take_along_axis(z, mx.array(e)[:, None], 1).mean().item())
            trim_prompt_cache(cache, len(e))
        return int(np.argmax(s))
    for name, exs in json.load(open("data/bench.json")).items():
        exs = exs[:3] if SMOKE else exs; ok = {a: [] for a in arms}
        for i, ex in enumerate(exs):
            if i % 25 == 0: print(f"scored {name} {i}/{len(exs)}", flush=True)
            t = tok.encode(ex["ctx"])
            for a, f in arms.items(): ok[a].append(answer(*f(t[:-1] if "endings" in ex else t), ex, t) == ex["gold"])
        nat = np.array(ok["native 1.7B"], float); print(f"\n{name} (n={len(exs)})")
        for a, v in ok.items():
            v = np.array(v, float); d = v - nat
            print(f"  {a:34s} acc {v.mean()*100:5.1f}%  retention {100*v.mean()/max(nat.mean(),1e-9):5.1f}%  diff vs native {100*d.mean():+5.1f} +- {196*d.std(ddof=1)/len(d)**.5:.1f} pp", flush=True)
            RES[f"{name}|{a}"] = v.tolist()
        save()

    print("\nPART 3: planted-fact recall vs context length", flush=True)
    rng, stream = random.Random(3), sum(held, [])
    for n in (1024,) if SMOKE else (1024, 2048, 4096, 8192):
        reps = 2 if SMOKE else 25; hit = {(a, k): [] for a in arms for k in ("codes", "words")}
        for i in range(reps):
            if i % 5 == 0: print(f"scored recall@{n} {i}/{reps}", flush=True)
            for kind in ("codes", "words"):
                ans = "".join(rng.choices("0123456789", k=5)) if kind == "codes" else rng.choice(WORDS)
                stem = f" The secret {kind[:-1]} for the {rng.choice(PLACES)} office is"; s = rng.randrange(len(stream) - n); at = rng.randrange(50, int(n * .9))
                d = stream[s:s + n]; t = (d[:at] + tok.encode(f"{stem} {ans}.") + d[at:])[:n]; q = tok.encode("\n\nReminder:" + stem)
                for a, f in arms.items(): m, c = f(t); hit[a, kind].append(found(ans, tok.decode(greedy(m, c, q, 12))))
        print(f"\nrecall @ {n} tokens (n={reps} each)")
        for a in arms: print(f"  {a:34s} codes {np.mean(hit[a,'codes']):.2f}  words {np.mean(hit[a,'words']):.2f}", flush=True)
        RES.update({f"recall{n}|{a}|{k}": [bool(x) for x in v] for (a, k), v in hit.items()}); save()
    print("ALL DONE")

if __name__ == "__main__": main()
