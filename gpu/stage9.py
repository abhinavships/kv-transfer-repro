"""Stage 9 (1.7B -> 14B, existing rank-512 map, no training): does transferred memory add anything over simply reading a few picked passages?

"Reread": the 14B looks at the transferred memory with the question, its own attention picks 1024 tokens, and it re-reads only those, in place.
Fixed before running:
 Pickers. keyword: 128-token chunks by idf overlap (stage 5). SP: speculative prefill (arXiv 2502.02789, 2603.02631): 1.7B attention, max over
  layers and heads, mean over 8 lookahead tokens, average pool 13, 32-token chunks. own: the 14B's attention over the TRANSFERRED memory, the 16 heads
  that best find planted facts on 24 made-up dev documents, minus the same heads' attention for a neutral question, 32-token chunks.
 Each picker is used two ways at the same budget: "only" (the 14B reads just those tokens) and "reread" (on top of transferred memory).
 Main comparisons: M1 "reread own" > "transfer". M2 "reread own" > the best of the three "only" arms. Control: re-reading random chunks.
 Also: "resized keys" = per-head mean and spread of the mapped keys set to the real ones (40 web documents), on ARC too.
 QuALITY: questions 1-8 of every article first, the rest only if the clock allows (never depending on scores). +- is a 95% interval over articles.
 Changed 5 minutes into the run for time only, before any score was seen: linked facts cut from 100 to 60 documents; finished parts are kept on restart.
python stage9.py [--tiny]
"""
import ast, collections, json, os, random, time
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
import kv14b as b, stage4 as s4, stage7 as s7, stage8 as s8, hybrid
from stage5 import excerpts
from kv14b import TINY, DEV, log, prefill, step, kvs, Source
NAT, SML, TR, SC, NO = "native 14B", "small 1.7B alone", "transfer", "transfer, resized keys", "14B, no document"
BUD, W, NH = (64, 16, 4) if TINY else (1024, 32, 16)
RES, OUT, T0, LIMIT = {}, "stage9_tiny.json" if TINY else "stage9.json", time.time(), 6300
if os.path.exists(OUT) and not TINY: RES.update(json.load(open(OUT)))
def save(): json.dump(RES, open(OUT + ".tmp", "w")); os.replace(OUT + ".tmp", OUT)

class Resized:
    def __init__(self, mp, fix): self.mp, self.fix = mp, fix
    def __call__(self, s, l, w):
        y = self.mp(s, l, w)
        if w: return y
        mx, my, r = self.fix[l]; return ((y.float().view(-1, b.H, b.D) - mx) * r + my).view(y.shape)

class Watch:
    """Records attention to the first T positions. stat 'mean': [layers, heads, T] averaged over the new tokens; 'max': [T] max over layers and heads, last new token."""
    def __init__(self, m):
        self.m, self.on = m, False
        for x in m.model.layers: x.self_attn.register_forward_hook(self.hook)
    def hook(self, mod, i, o):
        if self.on: a = o[1][0, :, :, :self.T].float(); self.out.append(a.mean(1) if self.stat == "mean" else a[:, -1].amax(0)); return (o[0], None)
    def __call__(self, cache, toks, T, stat):
        n0 = cache.get_seq_length(); self.on, self.T, self.stat, self.out = True, T, stat, []; self.m.config._attn_implementation = "eager"
        try: z = step(self.m, cache, toks)
        finally: self.on = False; self.m.config._attn_implementation = "sdpa"
        a = torch.stack(self.out); self.out = []; a[..., 0] = 0; assert a.isfinite().all(); return (a if stat == "mean" else a.amax(0)), z, n0
def chunk(a, w): return torch.stack([x.sum(-1) for x in a.split(w, -1)], -1)
def best(score, T, w, n):                               # sorted token positions of the best chunks, position 0 excluded (it is always native)
    top = score.topk(min(n // w, len(score))).indices.tolist(); return torch.tensor(sorted(p for j in top for p in range(j * w, min((j + 1) * w, T)) if p), device=DEV)
def back(c, n):                                          # drop everything after position n
    k = c.get_seq_length() - n
    if k > 0: c.crop(-k)
def norm(a): return a / (a.sum(-1, keepdim=True) + 1e-9)

def main():
    if TINY:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B"); torch.manual_seed(0); mk = lambda L_, h: Qwen3ForCausalLM(Qwen3Config(vocab_size=152000, hidden_size=256, intermediate_size=64, num_hidden_layers=L_, num_attention_heads=h, num_key_value_heads=8, head_dim=128, rope_theta=b.THETA)).eval(); s_m, t_m = mk(4, 16), mk(5, 40)
        fac, r = {(t, w): dict(g=("kv", (0, 1)), A=(torch.randn(2048, 32), .02), B=(torch.randn(32, 1024), .05), b=torch.zeros(1024), b_in=torch.zeros(32), rx=1.0, ry=1.0) for t in range(5) for w in (0, 1)}, 32
    else:
        tok = AutoTokenizer.from_pretrained(b.TGT); ld = lambda n: AutoModelForCausalLM.from_pretrained(n, dtype=torch.bfloat16, device_map=DEV, attn_implementation="sdpa").eval(); s_m, t_m = ld(b.SRC), ld(b.TGT); fac, r = torch.load("factors_r512.pt", map_location="cpu"), 512
    torch.set_grad_enabled(False); mp, src, Ls, Lt = s4.LowRank(fac, r).freeze(), Source(s_m), len(s_m.model.layers), len(t_m.model.layers); mp.p = {}; see_s, see_t = Watch(s_m), Watch(t_m)
    docs = [tok.encode(x) for x in json.load(open("docs3k.json"))[:60 if TINY else None]]; dev, held = (docs[40:], docs[20:40]) if TINY else (docs[1040:1240], docs[500:700]); D = json.load(open("stage7_data.json")); log("loaded", DEV)

    # ---- calibration, on web text only
    st = {}
    for d in dev[:3 if TINY else 40]:
        s, tc = src(d[:1024], Ls, keep=False), prefill(t_m, d[:1024])
        for l in range(Lt):
            for j, y in enumerate((mp(s, l, 0), b.content(tc, l)[0])): y = y[1:].float().view(-1, b.H, b.D).double(); a = st.setdefault((l, j), [0, 0, 0]); a[0] += len(y); a[1] = a[1] + y.sum(0); a[2] = a[2] + (y ** 2).sum(0)
    fix = {}
    for l in range(Lt): (mx, vx), (my, vy) = ((a[1] / a[0], (a[2] / a[0] - (a[1] / a[0]) ** 2).sum(-1)) for a in (st[l, 0], st[l, 1])); fix[l] = (mx.float(), my.float(), (vy / vx).sqrt().float()[:, None])
    q = torch.stack([fix[l][2] for l in range(Lt)]); RES["resize"] = q.flatten().tolist(); log(f"resize factor per head: mean {q.mean():.3f}, range {q.min():.3f} to {q.max():.3f}"); msc = Resized(mp, fix)
    neutral = tok.encode("\n\nQuestion: What is this text about?\nAnswer:")
    def mapped(p, m=mp, s=None): return b.build(t_m, m, s or src(p, Ls, keep=False), len(p), prefill(t_m, p[:1]), Lt)
    def look(c, t, T): a, _, n0 = see_t(c, t, T, "mean"); back(c, n0); return norm(a)
    rng, stream, M = random.Random(99), sum(dev[3:] if TINY else dev[40:], []), 0
    for _ in range(3 if TINY else 24):
        d, q, _, facts = s7.linked(rng, tok, stream, 600 if TINY else 3000); c = mapped(d); T = len(d); X = chunk(look(c, tok.encode("\n\n" + q), T) - look(c, neutral, T), W)
        for f in facts: t = tok.encode(f); p = next(j for j in range(T) if d[j:j + len(t)] == t) + len(t) // 2; M = M + torch.log1p((X > X[..., p // W, None]).sum(-1).float())
    hd = M.flatten().topk(NH, largest=False).indices; hl, hh = hd // M.shape[1], hd % M.shape[1]; RES["heads"] = [[int(x), int(y)] for x, y in zip(hl, hh)]; log("heads (layer, head):", RES["heads"])

    # ---- pickers
    def pk_own(c, Q, T, base): return best(chunk((look(c, Q, T)[hl, hh] - base).mean(0), W), T, W, BUD)
    def base_of(c, T): return look(c, neutral, T)[hl, hh]
    def pk_sp(c, Q, T):
        n0 = c.get_seq_length(); z, sc = step(s_m, c, Q), 0
        for _ in range(8): a, z, _ = see_s(c, [int(z[-1].argmax())], T, "max"); sc = sc + a
        back(c, n0); sc = torch.nn.functional.avg_pool1d(sc[None, None], 13, 1, 6, count_include_pad=False)[0, 0]; return best(chunk(sc, W), T, W, BUD)
    def pk_kw(P, key):
        w = 4 * W; ch = [P[i:i + w] for i in range(0, len(P), w)]; df = collections.Counter(t for x in ch for t in set(x)); k = set(key)
        return best(torch.tensor([sum(np.log(1 + len(ch) / df[t]) for t in set(x) & k) for x in ch]), len(P), w, BUD)
    def text(P, pos):                                   # picked tokens in order, gaps marked
        out, last, gap = [], None, tok.encode("\n...\n")
        for p in pos.tolist():
            if last is not None and p != last + 1: out += gap
            out.append(P[p]); last = p
        return tok.encode("Relevant excerpts:\n") + out
    class Reread:
        """with-block: the chosen rows are native inside, the transferred ones come back after."""
        def __init__(self, c, P, pos): self.c, self.P, self.pos = c, P, pos
        def __enter__(self): self.old = [tuple(x[:, :, self.pos].clone() for x in kvs(self.c, l)) for l in range(Lt)]; hybrid.recompute(t_m, self.c, self.P, self.pos); return self.c
        def __exit__(self, *a):
            for l, (k, v) in enumerate(self.old): K, V = kvs(self.c, l); K[:, :, self.pos], V[:, :, self.pos] = k, v

    def open_doc(P):
        s = src(P, Ls, keep=False); C = {TR: mapped(P, mp, s), SC: mapped(P, msc, s), NAT: prefill(t_m, P), SML: s.c}; return C, base_of(C[TR], len(P))
    def arms(P, C, base, Q, key, run):
        """run(model, cache or None, tokens) -> result; every arm reads the question natively."""
        T, o = len(P), {}
        for a in (NAT, TR, SC): o[a] = run(t_m, C[a], Q)
        o[SML], o[NO] = run(s_m, C[SML], Q), run(t_m, None, Q)
        pos = {"keyword": pk_kw(P, key), "SP": pk_sp(C[SML], Q, T), "own": pk_own(C[TR], Q, T, base)}
        for n, p in pos.items():
            o[f"only {n}"] = run(t_m, None, text(P, p) + Q)
            with Reread(C[TR], P, p) as c: o[f"reread {n}"] = run(t_m, c, Q)
        g = random.Random(T + len(Q)); n = -(-T // W); p = best(torch.tensor([g.random() for _ in range(n)]), T, W, BUD)
        with Reread(C[TR], P, p) as c: o["reread random"] = run(t_m, c, Q)
        return o, pos
    def report(name, ok, grp):
        g = np.unique(grp, return_inverse=True)[1]; A = {a: np.array(v, float) for a, v in ok.items()}; RES[name], RES[name + "|group"] = {a: list(v) for a, v in ok.items()}, g.tolist(); save()
        def ci(d): e = np.bincount(g, d - d.mean()); G = len(e); return f"{100*d.mean():+5.1f} +- {196*(G/max(G-1,1)*(e**2).sum())**.5/len(d):.1f}"
        for a, v in A.items(): log(f"  {name} {a:24s} {100*v.mean():5.1f}  vs transfer {ci(v-A[TR])}" + (f"  vs native {ci(v-A[NAT])}" if NAT in A else ""))
        only = [a for a in A if a.startswith("only")]
        if only: top = max(only, key=lambda a: A[a].mean()); log(f"  {name} n={len(g)} groups={g.max()+1}  M1 reread own vs transfer {ci(A['reread own']-A[TR])}  M2 vs best only ({top}) {ci(A['reread own']-A[top])}")

    # ---- self-checks: re-reading everything gives the native cache; leaving the block restores the transferred one
    P = held[0][:200]; c, nat, Q = mapped(P), prefill(t_m, P), tok.encode(" The"); z0, zn = step(t_m, c, Q)[-1], step(t_m, nat, Q)[-1]; back(c, 200); allp = torch.arange(1, 200, device=DEV)
    with Reread(c, P, allp): z1 = step(t_m, c, Q)[-1]; back(c, 200)
    z2 = step(t_m, c, Q)[-1]; e1, e0 = (z1 - zn).abs().mean().item(), (z0 - zn).abs().mean().item(); log(f"self-check: gap to native {e0:.3f} before, {e1:.3f} re-reading all; restored {torch.equal(z0, z2)}"); assert e1 < .25 * e0 + .05 and torch.equal(z0, z2); c = nat = None

    # ---- time to first token, 8K document, one ~60-token question
    P, Q = sum(held, [])[:600 if TINY else 8192], tok.encode("\n\nQuestion: Which of the people named in this text moved to another city, and what did they do there afterwards?\nAnswer:"); T = len(P); key = Q; tm = {}
    def own(): c = mapped(P); p = pk_own(c, Q, T, base_of(c, T)); return c, p
    def rr(): c, p = own(); hybrid.recompute(t_m, c, P, p); step(t_m, c, Q)
    def sp(): s = prefill(s_m, P); step(t_m, None, text(P, pk_sp(s, Q, T)) + Q)
    c = mapped(P); bs = base_of(c, T)
    def again():
        with Reread(c, P, pk_own(c, Q, T, bs)): step(t_m, c, Q); back(c, T)
    for rep in range(0 if "ttft" in RES else 2 if TINY else 6):
        for a, fn in {NAT: lambda: step(t_m, prefill(t_m, P), Q), SML: lambda: step(s_m, prefill(s_m, P), Q), TR: lambda: step(t_m, mapped(P), Q), "only keyword": lambda: step(t_m, None, text(P, pk_kw(P, key)) + Q), "only SP": sp, "reread own": rr, "reread own, next question": again}.items(): b.sync(); t0 = time.perf_counter(); fn(); b.sync(); tm.setdefault(a, []).append(time.perf_counter() - t0)
    c = None; tm = RES.setdefault("ttft", tm); md = {a: float(np.median(v[1:])) for a, v in tm.items()}
    for a, v in md.items(): log(f"  first word, {T} tokens: {a:26s} {1e3*v:8.1f} ms  {md[NAT]/v:.2f}x")
    save()

    # ---- long two-step questions, short written answers
    def long(name, items):
        if name in RES: return log(name, "already done")
        ok, txt = {}, {}
        for i, (P, q, answers) in enumerate(items):
            if i % 20 == 0: log(f"scored {name} {i}/{len(items)}")
            Q = tok.encode("\n\n" + q); C, base = open_doc(P)
            def run(m, c, t):
                n0 = c.get_seq_length() if c is not None else 0; k = c if c is not None else DynamicCache(); x = s7.generate(m, k, t, 1, 24, tok, ["\n"])[0]
                if c is not None: back(c, n0)
                return x
            o, _ = arms(P, C, base, Q, tok.encode(" " + q), run)
            for a, t in o.items(): ok.setdefault(a, []).append(int(s7.hit(t, answers))); txt.setdefault(a, []).append(t)
            C = None
        RES[name + "|text"] = txt; report(name, ok, list(range(len(items))))
    long("MuSiQue 8K", [(tok.encode(x["ctx"][:3000 if TINY else None]), f"Answer with a short phrase only.\nQuestion: {x['q']}\nAnswer:", x["answers"]) for x in D["musique"][:2 if TINY else None]])
    rng, hs, L = random.Random(11), sum(held, []), []
    for _ in range(2 if TINY else 60): d, q, a, _ = s7.linked(rng, tok, hs, 600 if TINY else 7400); L.append((d, q, [a]))
    long("linked facts 8K", L)

    # ---- ARC, all but the last prompt token transferred, as in stage 8 (native and small are in stage8.json)
    ok = {}; A = D["arc_test"][:3 if TINY else None]
    for i, x in enumerate(A):
        if i % 200 == 0: log(f"scored ARC {i}/{len(A)}")
        q, opts = s8.parse(x); t = tok.encode(q + "\nAnswer:"); s = src(t[:-1], Ls, keep=False)
        for a, m in ((TR, mp), (SC, msc)):
            c, v = mapped(t[:-1], m, s), []
            for o in opts: e = tok.encode(" " + o); lp = step(t_m, c, t[-1:] + e[:-1]).log_softmax(-1); v.append(float(lp[torch.arange(len(e)), torch.tensor(e)].sum())); c.crop(-len(e))
            ok.setdefault(a, []).append(int(int(np.argmax(v)) == x["gold"]))
    report("ARC", ok, list(range(len(A))))

    # ---- QuALITY
    letters = torch.tensor([tok.encode(" " + x)[0] for x in "ABCD"], device=DEV); by, ok, grp = collections.defaultdict(list), {}, []
    for x in sorted(json.load(open("quality_all.json")), key=lambda x: x["article"]): by[x["article"]].append(x)
    arts = list(by.items())[:2 if TINY else None]
    def run(m, c, t):
        z = step(m, c, t)[-1][letters]
        if c is not None: c.crop(-len(t))
        return int(z.argmax())
    for part, (lo, hi) in enumerate(((0, 8), (8, 99))):
        for k, (art, xs) in enumerate(arts):
            if k % 10 == 0: log(f"scored QuALITY part {part+1} article {k}/{len(arts)}, {len(grp)} questions")
            if not xs[lo:hi]: continue
            if part and time.time() - T0 > LIMIT: break
            P = tok.encode("Passage: " + art)[:400 if TINY else None]; C, base = open_doc(P)
            for x in xs[lo:hi][:2 if TINY else None]:
                o = ast.literal_eval(x["options"]) if isinstance(x["options"], str) else x["options"]; q = f"Question: {x['question']}\n" + "".join(f"{'ABCD'[j]}. {y}\n" for j, y in enumerate(o)); grp.append(k)
                for a, v in arms(P, C, base, tok.encode("\n\n" + q + "Answer:"), tok.encode(q), run)[0].items(): ok.setdefault(a, []).append(int(v == int(x["answer"])))
            C = None; RES["QuALITY partial"], RES["QuALITY partial|group"] = ok, list(grp); save()
        report("QuALITY first 8 per article" if part == 0 else "QuALITY", ok, list(grp))
    if not TINY: log(f"peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB")
    log("STAGE9 DONE")

if __name__ == "__main__": main()
