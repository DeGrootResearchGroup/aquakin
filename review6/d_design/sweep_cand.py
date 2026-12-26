from common import *
import itertools, warnings
from scipy.optimize import minimize
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 0)
def crit(F,c,sub):
    F=np.atleast_3d(F) if F.ndim==3 else F[None]
    v=[]
    for M in F:
        d=np.diag(M)
        if (d<=0).any(): return -np.inf
        s=1/np.sqrt(d); w=np.linalg.eigvalsh(M*np.outer(s,s))
        if w[0]<=1e-10*w[-1]: return -np.inf
        cov=np.linalg.inv(M); 
        if sub is not None: cov=cov[np.ix_(sub,sub)]
        w=1/np.linalg.eigvalsh(cov)[::-1]
        v.append({"D":np.log(w).sum(),"A":-(1/w).sum(),"E":w[0],"modified_E":-w[-1]/w[0]}[c])
    return np.mean(v)
bad=0
for it in range(120):
    p=rng.integers(1,4); nc=rng.integers(3,8); nd=rng.choice([1,1,3]); r=rng.choice([1,1,2])
    sc=10.**rng.uniform(-2,2,p) if rng.random()<.4 else np.ones(p)
    J=rng.normal(size=(nd,nc,r,p))*sc; F=np.einsum("dcri,dcrj->dcij",J,J)
    if rng.random()<.2: F[:,1]=F[:,0]
    c=rng.choice(["D","A","E","modified_E"]); names=[f"q{i}" for i in range(p)]
    sub=None if p==1 or rng.random()<.6 else sorted(rng.choice(p,rng.integers(1,p),replace=False).tolist())
    costs=None if rng.random()<.5 else np.round(rng.uniform(.5,3,nc),1); cc=np.ones(nc) if costs is None else costs
    mr=[1,2,None][rng.integers(3)]; ub=np.full(nc,mr or 99)
    req=None if rng.random()<.6 else [int(rng.integers(nc))]
    bud=float(rng.integers(2,6)) 
    base=None if rng.random()<.5 else np.diag(rng.uniform(.01,1,p)*sc**2)
    kw=dict(budget=bud,names=names,criterion=c,subset=None if sub is None else [names[i] for i in sub],costs=costs,required=req,max_repeats=mr,base=base)
    B=np.zeros((p,p)) if base is None else base
    lo=np.zeros(nc,int); 
    if req: lo[req[0]]=1
    best=-np.inf; bn=None
    def rec(i,n,left):
        global best,bn
        if i==nc:
            v=crit(B+np.einsum("c,dcij->dij",n,F),c,sub)
            if v>best+1e-12: best,bn=v,n.copy()
            return
        k=lo[i]
        while k<=ub[i] and k*cc[i]<=left+1e-9:
            n[i]=k; rec(i+1,n,left-k*cc[i]); k+=1
        n[i]=0
    rec(0,np.zeros(nc),bud)
    st=F if nd>1 else F[0]
    out=[]
    for meth in ("auto","greedy","exchange","relaxed"):
        if meth=="relaxed" and c in("E","modified_E"): continue
        try: d=aquakin.design_from_candidates(st,method=meth,param_draws_axis=0 if nd>1 else None,**kw)
        except ValueError as e: out.append((meth,"ERR",str(e)[:70])); continue
        sg=1 if c in("D","E") else -1
        v=crit(B+np.einsum("c,dcij->dij",d.counts,F),c,sub)*sg
        same=np.isclose(v,d.value,rtol=1e-6) or v==d.value or (not np.isfinite(v) and not np.isfinite(d.value)) or (c=="E" and v==-np.inf and d.value==0)
        feas=(d.counts@cc<=bud+1e-9) and (d.counts<=ub).all() and (d.counts>=lo).all() and np.isclose(d.cost,d.counts@cc)
        o=dict(m=meth,val=d.value,best=best*sg,ok=bool(same and feas))
        if meth=="auto" and best>-np.inf and not np.isclose(d.value,best*sg,rtol=1e-6): o["ok"]=False;o["n"]=(d.counts.tolist(),bn.tolist(),d.method)
        if d.bound is not None:
            if best>-np.inf and (best*sg>d.bound+1e-6*max(1,abs(best))if sg>0 else best*sg<d.bound*(1-1e-6)): o["ok"]=False;o["bound"]=d.bound
            q=p if sub is None else len(sub)
            eff=np.exp((d.value-d.bound)/q) if c=="D" else d.bound/d.value
            if np.isfinite(d.value) and not np.isclose(eff,d.efficiency,rtol=1e-4): o["ok"]=False;o["eff"]=(d.efficiency,eff)
            if d.gap>1e-5*max(1,abs(d.relaxed_value)): o["gap"]=(d.gap,d.relaxed_value)
            if d.equivalence and abs(d.equivalence[0]/d.equivalence[1]-1)>1e-4: o["eq"]=d.equivalence
        g=[ (crit(B+np.einsum("c,dcij->dij",d.counts+np.eye(nc)[i],F),c,sub)-v*sg) for i in range(nc)] if np.isfinite(d.value) and v!=-np.inf else None
        if g is not None and not np.allclose(g,d.gains,rtol=1e-5,atol=1e-7*max(1,abs(d.value))): o["gains"]=(g,d.gains.tolist());o["ok"]=False
        if not o["ok"] or "gap" in o or "eq" in o: out.append(o)
    if out: bad+=1; print(it,dict(p=int(p),nc=int(nc),nd=int(nd),r=int(r),c=str(c),sub=sub,mr=mr,req=req,bud=bud,costs=None if costs is None else costs.tolist(),base=base is not None),out)
print("cases flagged",bad)
