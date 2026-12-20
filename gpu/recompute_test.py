"""Does having the large model re-read the worst-mapped tokens help? Small pair (Qwen3-0.6B -> 1.7B) on a Mac, dev data only: ARC validation or RACE.

Everything but "Answer:" is transferred; hybrid.py then recomputes a share of tokens in place. Selectors: rank disagreement (raw, or normalised
per layer), random, last tokens. Needs data/ (get_data.py, get_bench.py), recall.py's maps and get_stage7.py. python gpu/recompute_test.py arc|race
"""
import json, sys, numpy as np, torch
from pathlib import Path
import kv14b as b; b.DEV = DEV = "mps"
import hybrid as hy
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
from safetensors.torch import load_file
torch.set_grad_enabled(False); R = str(Path(__file__).resolve().parent.parent) + "/"; SRC, TGT = "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"
tok=AutoTokenizer.from_pretrained(TGT); ld=lambda n:AutoModelForCausalLM.from_pretrained(n,dtype=torch.bfloat16,attn_implementation="sdpa").to(DEV).eval()
s,t=ld(SRC),ld(TGT); L=28; D=json.load(open(R+"gpu/stage7_data.json"))
M=load_file(R+"data/maps_k4.safetensors"); src=b.Source(s)
near=lambda l:sorted(range(L),key=lambda i:(abs(i-l),i))[:4]
maps={(l,w):(M[f"{l}.{w}.W"].to(DEV).float(),M[f"{l}.{w}.b"].to(DEV).float()) for l in range(L) for w in (0,1)}; del M
def outputs(p):
    st=src(p,L,keep=False); return {(l,w):torch.cat([st.kv(i)[w] for i in near(l)],1)@maps[l,w][0]+maps[l,w][1] for l in range(L) for w in (0,1)},st
def calib(ds):
    n=0;mu={};C={}
    for d in ds:
        y,_=outputs(d); n+=len(d)-1
        for k,v in y.items(): v=v[1:]; mu[k]=mu.get(k,0)+v.sum(0); C[k]=C.get(k,0)+v.T@v
    out={}
    for k in mu:
        m=mu[k]/n; c=(C[k]/n-torch.outer(m,m)).cpu().double(); e,E=torch.linalg.eigh(c); out[k]=(m,E.flip(1)[:,:128].float().to(DEV),float(c.trace()))
    return out
docs=[tok.encode(x)[:768] for x in json.load(open(R+"data/docs.json"))[:24]]; G=calib(docs)
def scores(y,p):
    raw=sum(hy.score_from_outputs(v,*G[k][:2]) for k,v in y.items()); nrm=sum(hy.score_from_outputs(v,*G[k][:2])/G[k][2] for k,v in y.items())
    return raw,nrm
def build(y,p):
    n=len(p); sink=b.prefill(t,p[:1]); c=DynamicCache()
    for l in range(L):
        k,v=(y[l,w].reshape(1,n,8,128).transpose(1,2) for w in (0,1)); sk,sv=b.kvs(sink,l)
        c.update(torch.cat([sk[:,:,:1],b.rope(k).to(sk.dtype)[:,:,1:]],2),torch.cat([sv[:,:,:1],v.to(sv.dtype)[:,:,1:]],2),l)
    return c
def clone(c):
    o=DynamicCache()
    for l in range(L): o.update(*(x.clone() for x in b.kvs(c,l)),l)
    return o
if __name__=="__main__":
    # exactness
    p=docs[0][:300]; y,_=outputs(p); c=build(y,p); hy.recompute(t,c,p,torch.arange(1,300,device=DEV)); q=tok.encode(" The"); a=b.step(t,c,q); r=b.step(t,b.prefill(t,p),q); raw=b.step(t,build(y,p),q)
    print("max logit diff: recompute all",float((a-r).abs().max()),"| mapped only",float((raw-r).abs().max()),flush=True)
    letters=torch.tensor([tok.encode(" "+x)[0] for x in "ABCDE"],device=DEV); ans=tok.encode("Answer:")
    race=json.load(open(R+"data/bench.json"))["RACE-high"][:150]
    which=sys.argv[1]; items=D["arc_val"][:250] if which=="arc" else race; ok={}; rng=np.random.default_rng(0)
    for i,x in enumerate(items):
        p=tok.encode(x["q"] if which=="arc" else x["ctx"]); T=len(p); y,st=outputs(p); base=build(y,p); R1,R2=scores(y,p); err=None
        arms={"transfer":base,"native":b.prefill(t,p)}
        rnd=torch.tensor(rng.random(T),dtype=torch.float32,device=DEV); pos=torch.arange(T,device=DEV).float()
        for f in (.1,.2,.3,.5):
            n=int(np.ceil(f*T))
            for nm,sc in (("rank",R1),("rank-norm",R2),("random",rnd),("last",pos)):
                if f in(.1,.5) and nm=="random": continue
                arms[f"{nm} {int(f*100)}%"]=hy.recompute(t,clone(base),p,hy.pick(sc,n))
        for a,c in arms.items(): ok.setdefault(a,[]).append(int(b.step(t,c,ans)[-1][letters[:x["n"]]].argmax())==x["gold"])
        ok.setdefault("0.6B alone",[]).append(int(b.step(s,st.c,ans)[-1][letters[:x["n"]]].argmax())==x["gold"])
    print(which,len(items))
    for a,v in ok.items(): d=np.array(v,float)-np.array(ok["transfer"],float); print(f"  {a:16s} {100*np.mean(v):5.1f}   vs transfer {100*d.mean():+5.1f} +- {196*d.std(ddof=1)/len(d)**.5:.1f}")
