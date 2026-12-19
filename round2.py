"""A: confirm exit 21 on 104 docs no sweep has touched. B: try to rescue exit 14/16 with 8 hidden-state features (dev docs)."""
import mlx.core as mx
import early_exit as ee
from kvmap import L, N_CAL

def main():
    src_m, tgt_m, tok, docs, full, late = ee.setup()
    cal, dev, fresh, stream = docs[:30], docs[N_CAL:N_CAL + 40], docs[N_CAL + 40:], sum(docs, [])
    met = ee.read_metric(tgt_m, docs[:10])
    print("STAGE A: confirm on untouched docs", flush=True)
    base, e21 = ee.Maps(full, late, L), ee.Maps(full, late, 21); st = ee.output_stats(e21, src_m, cal)
    arms = {"full source, full map": base, "exit 21/28, full map": e21,
            "exit 21/28, query r=512": ee.compress(e21, st, 512, met), "exit 21/28, query r=256": ee.compress(e21, st, 256, met)}
    ee.evaluate(arms, src_m, tgt_m, tok, fresh, seed=2, reps=1)
    ee.latency(arms, src_m, tgt_m, stream)
    del arms, base, e21, late; mx.clear_cache()

    print("STAGE B: richer features for early exits (dev docs)", flush=True)
    ee.EXITS, ee.LATE = (14, 16), "data/maps_late8.safetensors"
    ee.depths = lambda m: (0, 2, 4, m - 8, m - 6, m - 4, m - 2, m) if m > 14 else (0, 2, 4, 6, 8, 10, 12, 14)
    late8 = ee.fit_late(src_m, tgt_m, docs[:N_CAL])
    ee.evaluate({f"exit {m}/28, 8 feats": ee.Maps(full, late8, m) for m in ee.EXITS}, src_m, tgt_m, tok, dev, seed=1, reps=1)
    print("ALL DONE")

if __name__ == "__main__": main()
