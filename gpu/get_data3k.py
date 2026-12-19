"""Fetch FineWeb-Edu docs via the HF datasets-server (no `datasets` dependency)."""
import json, os, time, urllib.parse, urllib.request
os.makedirs("data", exist_ok=True)
docs, off = [], 0
while len(docs) < 3000:
    q = urllib.parse.urlencode(dict(dataset="HuggingFaceFW/fineweb-edu", config="default", split="train", offset=off, length=100))
    for attempt in range(6):
        try:
            rows = json.load(urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + q, timeout=60))["rows"]; break
        except Exception as e:
            print("retry", e); time.sleep(5 * (attempt + 1))
    else: raise SystemExit("datasets-server unavailable")
    docs += [r["row"]["text"] for r in rows if r["row"]["token_count"] > 1150]
    off += 100
    print(off, len(docs), flush=True)
json.dump(docs, open("gpu/docs3k.json", "w"))
