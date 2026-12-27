"""method='greedy' with A and D on ordinary pools (no cost, no base): efficiency against every design. The same pools on both trees."""
src=open("cand.py").read(); exec(src[:src.index("N=int(sys.argv")])
import sys
def pool2(nc,p,spread,seed): r=np.random.default_rng(seed); J=r.normal(size=(nc,p))*10.**r.uniform(-spread,spread,(nc,1)); return np.einsum("ci,cj->cij",J,J)
def decay(seed): 
    r=np.random.default_rng(seed); k,a0=r.uniform(.1,1),r.uniform(1,5); t=np.sort(r.uniform(.1,10,9)); J=np.stack([-t*a0*np.exp(-k*t),np.exp(-k*t),np.ones(9)*1.],1)/.1; return np.einsum("ci,cj->cij",J,J)
def ev(F,crit,b,meth,**k):
    nc=len(F); best=max(score(F[list(c)].sum(0),crit,None) for n in range(1,b+1) for c in itertools.combinations(range(nc),n)); o=DC(F,budget=b,criterion=crit,method=meth,**k); v=score(np.einsum("c,cij->ij",o.counts,F),crit,None); return float(np.exp((v-best)/F.shape[1])) if crit=="D" else (0. if not np.isfinite(v) else best/v)
for lab,mk,b in (("random, equal sizes, p=3, 4 of 8",lambda s:pool2(8,3,0.,s),4),("random, sizes 0.1-10, 4 of 8",lambda s:pool2(8,3,1.,s),4),("random, 6 of 9, p=3",lambda s:pool2(9,3,0.,s),6),("decay: k, A0, offset; 9 times, 4 of them",decay,4),("decay, 3 of 9",decay,3)):
    for crit in ("A","D"):
        for meth in ("greedy","exchange"):
            e=np.array([ev(mk(s),crit,b,meth) for s in range(60)]); print(T,f"{lab:42s}",crit,meth,"mean eff",round(e.mean(),4),"worst",round(e.min(),4),"below .9:",int((e<.9).sum()),"optimal:",int((e>1-1e-6).sum()),"of 60",flush=True)
