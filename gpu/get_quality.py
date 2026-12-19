"""QuALITY validation (long articles, 4 options) via the HF datasets-server."""
import json, time, urllib.parse, urllib.request
out, off = [], 0
while off < 2086:
    q = urllib.parse.urlencode(dict(dataset="emozilla/quality", config="default", split="validation", offset=off, length=20))
    for a in range(8):
        try: r = json.load(urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + q, timeout=90)); break
        except Exception as e: print("retry", e); time.sleep(6 * (a + 1))
    else: raise SystemExit("unavailable")
    assert not any(x["truncated_cells"] for x in r["rows"]), "truncated rows"
    out += [x["row"] for x in r["rows"]]; off += 20
print(len(out), {k: str(v)[:70] for k, v in out[0].items()}, "articles", len({x["article"] for x in out}), "mean chars", sum(len(x["article"]) for x in out) // len(out))
by = {}
for x in out: by.setdefault(x["article"], []).append(x)
out = [x for v in by.values() for x in v[:3]]; print("articles", len(by), "questions", len(out))
json.dump(out, open("gpu/quality.json", "w"))
