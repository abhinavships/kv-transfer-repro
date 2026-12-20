"""Stage 7: (A) long questions keyword search should miss, (B) retrain the map on question-shaped prompts to fix ARC, (C) MMLU and GSM8K.

Fixed before running. "transfer" = rank-512 map from stage 4; "transfer + MC" = the same map after part B's training.
 A passes if transfer beats the 14B reading 2048 keyword-picked tokens (about equal in time at 8K) AND beats the 1.7B alone (95% CIs above 0).
 B passes if "transfer + MC" beats the 1.7B alone on ARC with everything but "Answer:" transferred (95% CI above 0).
   Control: "1.7B + readout", a linear head on the 1.7B taught by the 14B on the same prompts. If it does as well, the map is not the reason.
 C has no pass mark. The prompt is transferred except the final "Answer:"; retention = accuracy / native 14B accuracy, as in arXiv 2608.03893.
MMLU and GSM8K are never trained on. python stage7.py [--tiny]
"""
import json, math, random, re, time
import numpy as np, torch
import torch.nn.functional as Fn
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
import kv14b as b, stage2 as s2, stage4 as s4
from stage5 import excerpts
from kv14b import TINY, DEV, log, prefill, kvs, step, ids, Source
NAT, SML, TR, MC = "native 14B", "small 1.7B alone", "transfer", "transfer + MC"
TRAIN_S, STEPS, LR, BS = (60, 4, 1e-4, 2) if TINY else (1500, 500, 1e-4, 8)
RES, T0 = {}, time.time()
def save(): json.dump(RES, open("stage7_tiny.json" if TINY else "stage7.json", "w"))
def ci(d): return f"{100*d.mean():+5.1f} +- {196*d.std(ddof=1)/len(d)**.5:.1f}"
def norm(s): return " ".join(re.sub(r"\b(a|an|the)\b|[^\w\s]", " ", s.lower()).split())
def hit(text, answers): t = f" {norm(text)} "; return any(f" {norm(a)} " in t for a in answers if norm(a))
def number(text): m = re.findall(r"-?\d[\d,]*\.?\d*", text.split("####")[1] if "####" in text else text); return m and (m[0] if "####" in text else m[-1]).replace(",", "").rstrip(".") or None
def same(x, gold):
    try: return abs(float(x) - float(gold)) < 1e-6
    except (TypeError, ValueError): return False

PEOPLE = "Dana Omar Lucia Pavel Ingrid Tomas Aisha Felix Noor Hugo Mina Viktor Leila Anton Priya Oscar Zara Emil Rosa Kenji Clara Yusuf Greta Marco Salma Dmitri Elena Bruno Fatima Henrik Julia Rahul".split()
CITIES = "Lisbon Oslo Denver Cairo Madrid Boston Dublin Tokyo Vienna Prague Nairobi Lima Seoul Athens Warsaw Helsinki Toronto Havana Jakarta Zurich Manila Berlin Chicago Mumbai Sydney Rome Geneva Santiago Budapest Bangkok Quito Naples".split()
THINGS = [f"{c} {o}" for c in "red blue green yellow black silver".split() for o in "folder suitcase bicycle umbrella notebook".split()]
def linked(rng, tok, stream, n, k=32):
    """Two facts in different places: who owns a thing, and which city that person works in. The question never names the person."""
    k = min(k, len(PEOPLE)); who, city, thing = rng.sample(PEOPLE, k), rng.sample(CITIES, k), rng.sample(THINGS, min(k, len(THINGS)))
    facts = [f" {p} works at the office in {c}." for p, c in zip(who, city)] + [f" The {t} belongs to {p}." for p, t in zip(who, thing)]; rng.shuffle(facts)
    o = rng.randrange(len(stream) - n); d, at, out, last = stream[o:o + n], sorted(rng.randrange(1, n) for _ in facts), [], 0
    for f, a in zip(facts, at): out += d[last:a] + tok.encode(f); last = a
    i = rng.randrange(len(thing)); return out + d[last:], f"Answer with the city name only.\nQuestion: In which city does the owner of the {thing[i]} work?\nAnswer:", city[i], (f" {who[i]} works at the office in {city[i]}.", f" The {thing[i]} belongs to {who[i]}.")

def stack(cs):                                          # same-length caches -> one batched cache
    out = DynamicCache()
    for l in range(len(cs[0].layers)): out.update(*(torch.cat([kvs(c, l)[j] for c in cs]) for j in (0, 1)), l)
    return out
def generate(model, cache, q, B, n, tok, stop):
    """Greedy for B rows that share one prompt suffix q; a row ends at the first stop string or end-of-text."""
    x, out, done = ids(q).expand(B, -1), [[] for _ in range(B)], [False] * B; eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>")}
    for _ in range(n):
        x = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1].argmax(-1, keepdim=True)
        for i, t in enumerate(x[:, 0].tolist()):
            if done[i]: continue
            if t in eos: done[i] = True
            else: out[i].append(t); done[i] = any(s in tok.decode(out[i][-12:]).lstrip() for s in stop)
        if all(done): break
    txt = [tok.decode(o).lstrip() for o in out]
    return [min((t.split(s)[0] for s in stop), key=len) for t in txt]

def train(mp, src, tgt, tok, prompts, vprompts, docs, vdocs, Ls, Lt):
    """Match the native 14B's next-token distribution at "Answer:" on question prompts, half the batch on web text so old skills stay."""
    ps = [x.requires_grad_(True) for x in mp.params()]; mp.ready = None; opt = torch.optim.AdamW(ps, lr=LR, weight_decay=0.0); rng, ans = random.Random(2), tok.encode("Answer:")
    def mc_kl(p):
        with torch.no_grad(): s, sink, ref = src(p, Ls, keep=False), prefill(tgt, p[:1]), Fn.log_softmax(step(tgt, prefill(tgt, p), ans), -1)
        lp = Fn.log_softmax(step(tgt, b.build(tgt, mp, s, len(p), sink, Lt), ans), -1); return (ref.exp() * (ref - lp)).sum(-1)[-1]
    def validate():
        with torch.no_grad(): return float(np.mean([mc_kl(p).item() for p in vprompts])), float(np.mean([s2.kl(mp, src, tgt, d, int(s2.LEN * .75), Ls, Lt).item() for d in vdocs]))
    (m0, w0), t0, stream = validate(), time.time(), sum(docs, []); best, state, hist = m0, [x.detach().cpu().clone() for x in ps], [(0, m0, w0)]; log(f"train 0  question KL {m0:.4f}  web KL {w0:.4f}")
    for it in range(1, STEPS + 1):
        frac = min(1, max((time.time() - t0) / TRAIN_S, it / STEPS))
        for x in opt.param_groups: x["lr"] = LR * min(1, it / 10) * 0.5 * (1 + math.cos(math.pi * frac))
        for j in range(BS):
            with torch.enable_grad():
                if j % 2: c = 16 if TINY else 192; n = rng.randrange(24, 64) if TINY else int(math.exp(rng.uniform(math.log(128), math.log(4096)))); o = rng.randrange(len(stream) - n - c - 1); loss = s2.kl(mp, src, tgt, stream[o:o + n + c + 1], n, Ls, Lt)
                else: loss = mc_kl(prompts(rng))
                (loss / BS).backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step(); opt.zero_grad(set_to_none=True); stop = frac >= 1
        if it % 25 == 0 or stop:
            m, w = validate(); hist.append((it, m, w)); log(f"train {it}  question KL {m:.4f}  web KL {w:.4f}  ({time.time()-t0:.0f}s)"); assert math.isfinite(m)
            if m < best and w < 1.15 * w0: best, state = m, [x.detach().cpu().clone() for x in ps]
        if stop: break
    for x, y in zip(ps, state): x.data.copy_(y); x.requires_grad_(False)
    RES["train"] = hist; save(); return mp.freeze()

def main():
    if TINY:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B"); torch.manual_seed(0); mk = lambda L_, h: Qwen3ForCausalLM(Qwen3Config(vocab_size=152000, hidden_size=256, intermediate_size=64, num_hidden_layers=L_, num_attention_heads=h, num_key_value_heads=8, head_dim=128, rope_theta=b.THETA)).eval(); s_m, t_m = mk(4, 16), mk(5, 40)
        fac = {(t, w): dict(g=("kv", (0, 1)), A=(torch.randn(2048, 32), .02), B=(torch.randn(32, 1024), .05), b=torch.zeros(1024), b_in=torch.zeros(32), rx=1.0, ry=1.0) for t in range(5) for w in (0, 1)}; r = 32
    else:
        tok = AutoTokenizer.from_pretrained(b.TGT); ld = lambda n: AutoModelForCausalLM.from_pretrained(n, dtype=torch.bfloat16, device_map=DEV, attn_implementation="sdpa").eval(); s_m, t_m = ld(b.SRC), ld(b.TGT); fac = torch.load("factors_r512.pt", map_location="cpu"); r = 512
    torch.set_grad_enabled(False); s_m.requires_grad_(False); t_m.requires_grad_(False); src, Ls, Lt = Source(s_m), len(s_m.model.layers), len(t_m.model.layers); D = json.load(open("stage7_data.json"))
    docs = [d for d in (tok.encode(x)[:s2.LEN] for x in json.load(open("docs3k.json"))[:80 if TINY else None]) if len(d) == s2.LEN]; held, val, tr = (docs[6:16], docs[16:18], docs[18:40]) if TINY else (docs[500:1000], docs[1010:1034], docs[1040:]); hs = sum(held, [])
    ans, letters = tok.encode("Answer:"), torch.tensor([tok.encode(" " + x)[0] for x in "ABCDE"], device=DEV); N = lambda xs, n: xs[:3 if TINY else n]
    shot = lambda x: f"{x['q']}Answer: {'ABCDE'[x['gold']]}\n\n"
    log("loaded")

    # ---- B: training
    pool = D["mc_train"]; few = lambda g: tok.encode("".join(shot(x) for x in g.sample(pool, g.choice([0, 0, 1, 3, 5]))) + g.choice(pool)["q"])
    maps = {TR: s4.LowRank(fac, r).freeze()}; maps[MC] = train(s4.LowRank(fac, r), src, t_m, tok, few, [tok.encode(x["q"]) for x in D["arc_val"][:2 if TINY else 150]], tr, val, Ls, Lt)
    if not TINY: torch.save({k: [x.half().cpu() for x in v] for k, v in maps[MC].ready.items()}, "mc_r512.pt")
    def hidden(p): return s_m.model(input_ids=ids(p + ans), use_cache=False).last_hidden_state[0, -1].float()
    g = random.Random(5); X, Y = [], []
    for x in g.sample(pool, 20 if TINY else 3000): p = tok.encode(x["q"]); X.append(hidden(p)); z = step(t_m, None, p + ans)[-1][letters]; Y.append(z - z[:4].mean())
    X, Y = torch.stack(X).double(), torch.stack(Y).double(); mx, my = X.mean(0), Y.mean(0); A, hold = X - mx, len(X) // 5
    def ridge(a, y, lam): return torch.linalg.solve(a.T @ a + lam * (a * a).sum() / a.shape[1] * torch.eye(a.shape[1], device=a.device, dtype=a.dtype), a.T @ y)
    lam = min((1e-3, 1e-2, 1e-1, 1., 10.), key=lambda v: ((A[:hold] @ ridge(A[hold:], (Y - my)[hold:], v) - (Y - my)[:hold]) ** 2).mean().item()); W = ridge(A, Y - my, lam); log("readout ridge", lam)

    def choice(name, prompts, extra=False):             # multiple choice, everything but "Answer:" transferred
        ok = {}
        for i, (p, x) in enumerate(prompts):
            if i % 200 == 0: log(f"scored {name} {i}/{len(prompts)}")
            p = tok.encode(p); s, sink = src(p, Ls, keep=False), prefill(t_m, p[:1]); z = {NAT: step(t_m, prefill(t_m, p), ans)[-1][letters]}
            for a, m in maps.items(): z[a] = step(t_m, b.build(t_m, m, s, len(p), sink, Lt), ans)[-1][letters]
            z[SML] = step(s_m, s.c, ans)[-1][letters]   # last: this extends the source cache
            if extra: z["1.7B + readout"] = (hidden(p).double() - mx) @ W + my
            for a, v in z.items(): ok.setdefault(a, []).append(int(int(v[:x["n"]].argmax()) == x["gold"]))
        report(name, ok)
    def report(name, ok, ref=(SML,)):
        RES[name] = ok; save(); V = {a: np.array(v, float) for a, v in ok.items()}
        for a, v in V.items(): log(f"  {name} {a:24s} acc {100*v.mean():5.1f}  retention {100*v.mean()/max(V[NAT].mean(), 1e-9):5.1f}%  " + "  ".join(f"vs {q} {ci(v-V[q])}" for q in ref) + f"  (n={len(v)})")
    choice("ARC", [(x["q"], x) for x in N(D["arc_test"], None)], True)

    # ---- A: long two-step questions. Question read natively by every arm.
    def long(name, items, budget):
        ok, txt = {}, {}
        for i, (P, q, answers) in enumerate(items):
            if i % 25 == 0: log(f"scored {name} {i}/{len(items)}")
            Q = tok.encode("\n\n" + q); key = tok.encode(" " + q); head = tok.encode("Relevant excerpts:\n"); s, sink = src(P, Ls, keep=False), prefill(t_m, P[:1]); out = {}
            big = stack([prefill(t_m, P)] + [b.build(t_m, m, s, len(P), sink, Lt) for m in maps.values()])
            out.update(zip([NAT, *maps], generate(t_m, big, Q, 1 + len(maps), budget, tok, ["\n"]))); big = None
            out[SML] = generate(s_m, s.c, Q, 1, budget, tok, ["\n"])[0]
            for k in (4, 16): out[f"14B, {k*128} keyword tokens"] = generate(t_m, DynamicCache(), head + excerpts(P, key, k) + Q, 1, budget, tok, ["\n"])[0]
            out["14B, no document"] = generate(t_m, DynamicCache(), Q, 1, budget, tok, ["\n"])[0]
            for a, t in out.items(): ok.setdefault(a, []).append(int(hit(t, answers))); txt.setdefault(a, []).append(t)
        RES[name + "|text"] = txt; report(name, ok, (SML, "14B, 2048 keyword tokens"))
    rng = random.Random(11); L = []
    for _ in range(2 if TINY else 150): d, q, a, _ = linked(rng, tok, hs, 600 if TINY else 7400); L.append((d, q, [a]))
    long("linked facts 8K", L, 32)
    long("MuSiQue 8K", [(tok.encode(x["ctx"][:3000 if TINY else None]), f"Answer with a short phrase only.\nQuestion: {x['q']}\nAnswer:", x["answers"]) for x in N(D["musique"], None)], 32)

    # ---- C: the paper's benchmarks
    choice("MMLU 5-shot", [("".join(map(shot, D["mmlu_dev"][x["subject"]][:5])) + x["q"], x) for x in N(D["mmlu"], None)], True)
    ok, txt = {}, {}; pre = "".join(f"Question: {x['q']}\nAnswer: {x['a']}\n\n" for x in D["gsm_shots"])
    for i, x in enumerate(N(D["gsm"], None)):
        if i % 25 == 0: log(f"scored GSM8K {i}")
        p = tok.encode(pre + f"Question: {x['q']}\n"); s, sink = src(p, Ls, keep=False), prefill(t_m, p[:1]); big = stack([prefill(t_m, p)] + [b.build(t_m, m, s, len(p), sink, Lt) for m in maps.values()]); n = 6 if TINY else 320
        out = dict(zip([NAT, *maps], generate(t_m, big, ans, 1 + len(maps), n, tok, ["\nQuestion:", "\n\n"]))); out[SML] = generate(s_m, s.c, ans, 1, n, tok, ["\nQuestion:", "\n\n"])[0]
        for a, t in out.items(): ok.setdefault(a, []).append(int(same(number(t), x["gold"]))); txt.setdefault(a, []).append(t)
        if i % 25 == 24: RES["GSM8K"], RES["GSM8K|text"] = ok, txt; save()
    RES["GSM8K|text"] = txt; report("GSM8K 8-shot", ok); log(f"STAGE7 DONE in {(time.time()-T0)/60:.0f} min")

def selfcheck():
    assert hit("The Oslo.", ["Oslo"]) and not hit("Oslofjord", ["Oslo"]) and hit("in the United States of America", ["United States"])
    assert number("so 5+3=8\n#### 1,208") == "1208" and number("It is 3 then 18.") == "18" and number("none") is None and same("18.0", "18") and not same(None, "18")
if __name__ == "__main__": selfcheck(); main()
