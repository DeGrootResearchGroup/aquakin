"""design_from_candidates against every affordable design, scored by my own criterion (longdouble-free: matrices balanced to unit diagonal first)."""
import warnings; warnings.simplefilter("ignore")
import os,itertools,json,sys,numpy as np,aquakin,collections
from aquakin import design_from_candidates as DC
T=os.environ["TREE"]
def bal(M): 
    d=np.sqrt(np.diag(M)); d=np.where(d>0,d,1.); return M/np.outer(d,d),d
def score(M,crit,sub):
    """larger better; -inf when not determined"""
    p=len(M); s=list(range(p)) if sub is None else sub; n=[i for i in range(p) if i not in s]; R,d=bal(M)
    F=R[np.ix_(s,s)]
    if n: F=F-R[np.ix_(s,n)]@np.linalg.pinv(R[np.ix_(n,n)],rcond=1e-10,hermitian=True)@R[np.ix_(n,s)]
    w,U_=np.linalg.eigh(F)
    if not w[0]>1e-9*max(w[-1],1e-9) or np.diag(M)[s].min()<=0: return -np.inf
    D=d[s]
    if crit=="D": return float(np.linalg.slogdet(F)[1]+2*np.log(D).sum())
    Ci=(U_/w)@U_.T/np.outer(D,D)
    if crit=="A": return -float(np.trace(Ci))
    return 1/float(np.linalg.eigvalsh(Ci)[-1])
rng=np.random.default_rng(4); res=collections.defaultdict(collections.Counter); worst={}; same=collections.Counter()
def one(tag,F,crit,meth,**k):
    """F (nd,nc,p,p)"""
    nd,nc,p,_=F.shape; cost=np.asarray(k.get("costs",np.ones(nc)),float); B=k["budget"]; mr=k.get("max_repeats",1); base=k.get("base"); sub=k.pop("sub",None)
    b0=np.zeros((p,p)) if base is None else base; best=-np.inf
    for c in itertools.product(range(mr+1),repeat=nc):
        c=np.array(c)
        if c@cost>B*(1+1e-12) or not c.any(): continue
        best=max(best,np.mean([score(b0+np.einsum("c,cij->ij",c,F[d]),crit,sub) for d in range(nd)]))
    kw={**k,"names":[f"p{i}" for i in range(p)]}; kw["subset"]=None if sub is None else [f"p{i}" for i in sub]
    if meth=="exchange-big": kw["method"]="auto"; kw["exhaustive_limit"]=0
    else: kw["method"]=meth
    r=res[tag,crit,meth]; r["n"]+=1
    try: o=DC(F if nd>1 else F[0],criterion=crit,param_draws_axis=0 if nd>1 else None,**kw)
    except Exception as e: r["error "+type(e).__name__+str(e)[:50]]+=1; return None
    v=np.mean([score(b0+np.einsum("c,cij->ij",o.counts,F[d]),crit,sub) for d in range(nd)]); r["over budget"]+=o.counts@cost>B*(1+1e-9)
    if not np.isfinite(best): r["none determines"]+=1; r["  and value finite"]+=bool(np.isfinite(o.value)); return o
    if not np.isfinite(v): r["NOT DETERMINED though one is"]+=1; return o
    eff=np.exp((v-best)/(p if sub is None else len(sub))) if crit=="D" else (best/v if crit=="A" else v/best); r["short >1e-6"]+=eff<1-1e-6; r["eff<.9"]+=eff<.9; r["eff<.5"]+=eff<.5; worst[tag,crit,meth]=min(worst.get((tag,crit,meth),1.),round(float(eff),4))
    rv=o.value if crit!="A" else -o.value; r["value misreported"]+=abs(rv-v)>1e-5*max(1,abs(v)) if crit=="D" else abs(rv/v-1)>1e-5
    return o
def pool(nd,nc,p,rank=1,scale=0.,zero=0.):
    J=rng.normal(size=(nd,nc,rank,p))*10.**rng.uniform(-1,1,(1,nc,1,1)); J*=(rng.random((1,nc,1,p))>=zero); s=10.**(scale*rng.uniform(-1,1,p)); J=J*s; return np.einsum("dcri,dcrj->dcij",J,J)
N=int(sys.argv[1]) if len(sys.argv)>1 else 12
for i in range(N):
    for crit in ("D","A","E"):
        for meth in ("auto","greedy","exchange","exchange-big"):
            st=rng.bit_generator.state
            one("plain",pool(1,7,3),crit,meth,budget=4.); one("scales 1e8",pool(1,7,3,scale=4.),crit,meth,budget=4.); one("sparse",pool(1,8,3,zero=.6),crit,meth,budget=4.)
            F=pool(1,7,3,scale=3.); F[:,3]=F[:,2]; F[:,5]=F[:,2]; one("duplicates",F,crit,meth,budget=3.); one("costs",pool(1,7,3),crit,meth,budget=4.,costs=rng.uniform(.5,3.,7))
            F=pool(3,6,3,zero=.5); F[:,:,2,:]=0; F[:,:,:,2]=0; one("draws + subset + unseen",F,crit,meth,budget=3.,sub=[0,1]); F=pool(3,7,4,zero=.5,scale=2.); one("draws + subset + sparse nuisance",F,crit,meth,budget=3.,sub=[0,1])
            one("repeats",pool(1,5,2,scale=3.),crit,meth,budget=4.,max_repeats=3); one("dear: few determine",pool(1,7,3,zero=.5),crit,meth,budget=3.); one("singular base",pool(1,6,3),crit,meth,budget=2.,base=np.diag([1.,0.,0.]))
for k,r in res.items(): print(T,*k,{a:int(b) for a,b in r.items() if b},"worst eff",worst.get(k),flush=True)
