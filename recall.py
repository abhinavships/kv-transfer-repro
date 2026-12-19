"""Does mapped context survive transfer? Plant a fact early in a document, ask for it at the end.

Two fact types: a common word (semantic) and a 5-digit code (exact string). Greedy; a hit means
the full answer appears in the first 12 tokens (strict next-token match failed correct quoted answers).
"""
import json, os, random, re
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from kvmap import SRC, TGT, N_CAL, P, C, L, prefill, kv, fit, apply_map, build_cache

PLACES = ["Lisbon", "Oslo", "Denver", "Cairo", "Madrid", "Boston", "Dublin", "Tokyo"]
WORDS = ["apple", "river", "silver", "garden", "window", "orange", "tiger", "coffee", "winter", "mountain",
         "piano", "bridge", "forest", "candle", "rocket", "butter"]
MAPS, N, LEN = "data/maps_k4.safetensors", 100, 768

def greedy(model, cache, toks, n):
    out, x = [], toks
    for _ in range(n):
        x = [model(mx.array(x)[None], cache=cache)[0, -1].argmax().item()]; out += x
    return out

def found(ans, text):
    return re.search(rf"(?<!\w){ans}(?!\w)", text, re.I) is not None

def main():
    assert found("rocket", ' "Rocket".') and not found("4321", " 43215") and not found("43248", " 4321. The")
    src_m, tok = load(SRC); tgt_m, _ = load(TGT)
    docs = [d for d in (tok.encode(t)[:P + C] for t in json.load(open("data/docs.json"))) if len(d) == P + C]
    if not os.path.exists(MAPS):
        m = fit(src_m, tgt_m, docs[:N_CAL], (4,), (1e-3,))[4, 1e-3]
        mx.save_safetensors(MAPS, {f"{l}.{w}.{n}": a for (l, w), p in m.items() for n, a in zip("Wb", p)})
    z = mx.load(MAPS); maps = {(l, w): (z[f"{l}.{w}.W"], z[f"{l}.{w}.b"]) for l in range(L) for w in (0, 1)}
    held = docs[N_CAL:][:N]; assert len(held) == N, len(held)
    rng, hits = random.Random(0), {}
    for d in held:
        for kind in ("word", "digits"):
            place = rng.choice(PLACES)
            ans = rng.choice(WORDS) if kind == "word" else "".join(rng.choices("0123456789", k=5))
            stem = f" The secret {'word' if kind == 'word' else 'code'} for the {place} office is"
            a = tok.encode(" " + ans); fact = tok.encode(stem) + a + tok.encode(".")
            at = rng.randrange(50, 500)
            ctx = (d[:at] + fact + d[at:])[:LEN]; q = tok.encode("\n\nReminder:" + stem)
            nat, sc = prefill(tgt_m, ctx), prefill(src_m, ctx)
            nk = kv(nat, LEN); mk = apply_map(maps, 4, kv(sc, LEN))
            run = lambda layers, tail: greedy(tgt_m, build_cache(tgt_m, layers, nat, LEN - tail), ctx[LEN - tail:] + q, 12)
            arms = {
                "native 1.7B": lambda: greedy(tgt_m, prefill(tgt_m, ctx), q, 12),
                "source 0.6B alone": lambda: greedy(src_m, prefill(src_m, ctx), q, 12),
                "tail 128 only": lambda: greedy(tgt_m, make_prompt_cache(tgt_m), ctx[-128:] + q, 12),
                "mapped": lambda: run(mk, 0),
                "mapped + native tail 128": lambda: run(mk, 128),
                "mapped K, native V": lambda: run([(x[0], y[1]) for x, y in zip(mk, nk)], 0),
                "native K, mapped V": lambda: run([(y[0], x[1]) for x, y in zip(mk, nk)], 0),
            }
            for n, f in arms.items(): hits.setdefault((n, kind), []).append(found(ans, tok.decode(f())))
    print(f"{'arm':28s} {'word':>6s} {'digits':>7s}   answer found, n={N} each")
    for n in arms: print(f"{n:28s} {np.mean(hits[n, 'word']):6.2f} {np.mean(hits[n, 'digits']):7.2f}")

if __name__ == "__main__": main()
