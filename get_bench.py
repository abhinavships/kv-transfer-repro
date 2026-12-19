"""Fetch small multiple-choice benchmark slices via the HF datasets-server."""
import json, time, urllib.parse, urllib.request
def rows(ds, cfg, split, n):
    out = []
    while len(out) < n:
        q = urllib.parse.urlencode(dict(dataset=ds, config=cfg, split=split, offset=len(out), length=min(100, n - len(out))))
        for a in range(6):
            try: r = json.load(urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + q, timeout=60))["rows"]; break
            except Exception as e: print("retry", ds, e); time.sleep(5 * (a + 1))
        else: raise SystemExit(f"{ds} unavailable")
        if not r: break
        out += [x["row"] for x in r]
    return out
def mc(ctx, q, opts, gold): return dict(ctx=f"{ctx}Question: {q}\n" + "".join(f"{'ABCDE'[i]}. {o}\n" for i, o in enumerate(opts)), n=len(opts), gold=gold)
B = {}
B["ARC-Challenge"] = [mc("", r["question"], r["choices"]["text"], r["choices"]["label"].index(r["answerKey"])) for r in rows("allenai/ai2_arc", "ARC-Challenge", "test", 300)]
B["RACE-high"] = [mc("Passage: " + r["article"] + "\n\n", r["question"], r["options"], "ABCD".index(r["answer"])) for r in rows("ehovy/race", "high", "test", 300)]
B["HellaSwag"] = [dict(ctx=r["ctx"], endings=r["endings"], gold=int(r["label"])) for r in rows("Rowan/hellaswag", "default", "validation", 300)]
for k, v in B.items(): print(k, len(v), repr(v[0])[:260])
json.dump(B, open("data/bench.json", "w"))
