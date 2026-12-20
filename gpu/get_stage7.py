"""Data for stage 7 via the HF datasets-server: long two-step questions, MMLU, GSM8K, and multiple-choice TRAINING prompts for the map.

Run from the repo root. Training prompts come only from train splits; any question that also appears in a test set is dropped.
"""
import json, os, random, re, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
def page(ds, cfg, split, off, n=100):
    q = urllib.parse.urlencode(dict(dataset=ds, config=cfg, split=split, offset=off, length=n))
    for a in range(10):
        try: r = json.load(urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + q, timeout=90)); break
        except Exception as e: print("retry", ds, off, e, flush=True); time.sleep(6 * (a + 1))
    else: raise SystemExit(f"{ds} unavailable")
    assert not any(x["truncated_cells"] for x in r["rows"]), "truncated rows"
    return [x["row"] for x in r["rows"]], r["num_rows_total"]
def rows(ds, cfg, split, limit=None, n=100):
    first, total = page(ds, cfg, split, 0, n); total = min(total, limit or total)
    with ThreadPoolExecutor(3) as ex: rest = list(ex.map(lambda o: page(ds, cfg, split, o, n)[0], range(n, total, n)))
    out = (first + sum(rest, []))[:total]; print(ds, cfg, split, len(out), flush=True); return out
def mc(q, opts, gold): return dict(q=f"Question: {q}\n" + "".join(f"{'ABCDE'[i]}. {o}\n" for i, o in enumerate(opts)), n=len(opts), gold=gold)
def arc(r, stem="question"): return mc(r[stem], r["choices"]["text"], r["choices"]["label"].index(r["answerKey"]))

def main():
    rng, B = random.Random(0), {}
    ARC = "allenai/ai2_arc"
    B["arc_test"] = [arc(r) for r in rows(ARC, "ARC-Challenge", "test") if len(r["choices"]["text"]) <= 5]
    B["arc_val"] = [arc(r) for r in rows(ARC, "ARC-Challenge", "validation") if len(r["choices"]["text"]) <= 5]
    test = rows("cais/mmlu", "all", "test"); dev = {}
    for r in rows("cais/mmlu", "all", "dev"): dev.setdefault(r["subject"], []).append(mc(r["question"], r["choices"], r["answer"]))
    B["mmlu_dev"], B["mmlu"] = dev, [dict(mc(r["question"], r["choices"], r["answer"]), subject=r["subject"]) for r in rng.sample(test, 1000)]
    key = lambda x: re.sub(r"\W+", "", x["q"].split("\nA. ")[0].lower())
    seen = {key(x) for x in B["arc_test"] + B["arc_val"]} | {key(mc(r["question"], r["choices"], 0)) for r in test}
    tr = [arc(r) for c in ("ARC-Challenge", "ARC-Easy") for r in rows(ARC, c, "train")] + [arc(r, "question_stem") for r in rows("allenai/openbookqa", "main", "train", 3000)]
    B["mc_train"] = [x for x in tr if x["n"] <= 5 and key(x) not in seen]; print("train prompts", len(B["mc_train"]), "dropped", len(tr) - len(B["mc_train"]))
    gs = lambda r: dict(q=r["question"], a=re.sub(r"<<.*?>>", "", r["answer"]), gold=r["answer"].split("####")[1].strip().replace(",", ""))
    B["gsm_shots"], B["gsm"] = [gs(r) for r in rows("openai/gsm8k", "main", "train", 8)], [gs(r) for r in rows("openai/gsm8k", "main", "test", 200)]
    mu = rows("bdsaglam/musique", "answerable", "validation", n=50); pool = [(p["title"], p["paragraph_text"]) for r in mu for p in r["paragraphs"]]
    B["musique"] = []
    for r in rng.sample(mu, 200):                       # own paragraphs + filler paragraphs from other questions, shuffled, about 8K tokens
        gold = [(p["title"], p["paragraph_text"]) for p in r["paragraphs"] if p["is_supporting"]]; ps = {(p["title"], p["paragraph_text"]) for p in r["paragraphs"]}; own = len(ps)
        names = [a.lower() for a in [r["answer"], *r["answer_aliases"]]]; ps = sorted(ps)
        while sum(len(t) + len(x) for t, x in ps) < 34000:
            p = rng.choice(pool)
            if p not in ps and not any(a in (p[0] + p[1]).lower() for a in names): ps.append(p)
        rng.shuffle(ps); B["musique"].append(dict(ctx="".join(f"{t}\n{x}\n\n" for t, x in ps), q=r["question"], answers=[r["answer"], *r["answer_aliases"]], gold=[x for _, x in gold], hops=len(gold)))
    json.dump(B, open("gpu/stage7_data.json", "w")); print({k: len(v) for k, v in B.items()}, os.path.getsize("gpu/stage7_data.json") // 1000, "KB")
if __name__ == "__main__": main()
