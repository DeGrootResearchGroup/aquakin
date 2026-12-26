"""optimize_experiment vs dense grid; reported values vs numpy."""
from common import *
from scipy.optimize import minimize
import itertools
m=load(CHAIN); r=tight(m,rtol=1e-8); rng=np.random.default_rng(1); order=[m.param_index[n] for n in NAMES]
tr0={"r1.k1":"positive_log","r2.k2":"none","r3.s":"logit"}; p0=np.array([.3,.12,.2])
def J(free,obs,C0,t,p,sig):
    th=[p[NAMES.index(n)] for n in free]; out=[]
    for n in free:
        q=p.astype(complex); i=NAMES.index(n); q[i]+=1e-20j
        d={"positive_log":p[i],"none":1,"logit":p[i]*(1-p[i])}[tr0[n]]
        out.append(chain_ref(*q,C0,293.15,t)[:,["ABC".index(o) for o in obs]].imag/1e-20*d/sig)
    return np.stack(out,-1).reshape(-1,len(free))
def crit(F,c,sub):
    cov=np.linalg.inv(F); 
    if sub: cov=cov[np.ix_(sub,sub)]
    w=1/np.linalg.eigvalsh(cov)[::-1]
    return {"D":np.log(w).sum(),"A":(1/w).sum(),"E":w[0],"modified_E":w[-1]/w[0]}[c]
from functools import lru_cache
ONLY=set(map(int,sys.argv[1:]))
for it in range(16):
    c=["D","A","E","modified_E"][it%4]; free=[["r1.k1","r2.k2"],["r1.k1","r3.s"],NAMES][rng.integers(3)]
    obs=[["A","B"],["B"],["B","C"]][rng.integers(3)] if len(free)<3 else ["A","B"]
    nt=len(free)if len(free)==3 else rng.integers(2,4); sub=None if rng.random()<.6 else [0]; gap=rng.choice([0,3.]); base=rng.random()<.4; dose=rng.random()<.5; nd=rng.choice([1,1,3])
    draws=np.array([p0*np.exp(.2*rng.normal(size=3)) for _ in range(nd)]) if nd>1 else p0[None]
    dj=np.zeros_like(draws); dj[:,order]=draws
    C0=np.array([1.,.2,.1]); t0=np.linspace(2,18,nt); unit=rng.choice([None,"min"]); f=60 if unit else 1
    bt=np.array([4.,9.])
    b=[aquakin.Experiment(jnp.asarray([.5,.2,.1]),jnp.asarray(bt),.05,observed_species=["A","B"])] if base else None
    kw=dict(criterion=str(c),subset=[free[0]] if sub else None,base=b,param_draws=jnp.asarray(dj) if nd>1 else None,params=jnp.asarray(dj[0]))
    if ONLY and it not in ONLY: continue
    try: res=aquakin.optimize_experiment(r,aquakin.Experiment(jnp.asarray(C0),jnp.asarray(t0/f),.02,observed_species=obs,time_unit=unit),free,time_bounds=(.5/f,40./f),min_spacing=gap/f,initial_bounds={"B":(0.01,2.)} if dose else None,**kw)
    except Exception as e: print(it,c,free,obs,"ERR",type(e).__name__,str(e)[:150]); continue
    # grid tables
    g=np.linspace(.5,40,80)
    def tab(B0): return [J(free,obs,[1.,B0,.1],g,p,.02).reshape(80,len(obs),-1) for p in draws]
    FB=[(lambda Q:Q.T@Q)(J(free,["A","B"],[.5,.2,.1],bt,p,.05)) if base else 0 for p in draws]
    sg=1 if c in("D","E") else -1; best=(-np.inf,)
    def val(t,B0):
        try: return np.mean([crit((lambda Q:Q.T@Q)(J(free,obs,[1.,B0,.1],t,p,.02))+fb,c,sub) for p,fb in zip(draws,FB)])*sg
        except np.linalg.LinAlgError: return -np.inf
    for B0 in ([.01,.5,1.,2.] if dose else [.2]):
        T=tab(B0); I=[np.einsum("toi,toj->tij",x,x) for x in T]
        for s in itertools.combinations(range(0,80,2 if nt<3 else 4),nt):
            if gap and np.min(np.diff(g[list(s)]))<gap: continue
            try: v=np.mean([crit(i[list(s)].sum(0)+fb,c,sub) for i,fb in zip(I,FB)])*sg
            except np.linalg.LinAlgError: continue
            if v>best[0]: best=(v,g[list(s)],B0)
    e=res.experiments[0]; t=np.asarray(e.t_obs)*f; B0=float(e.C0[1]); mine=val(t,B0)*sg
    init=val(t0,.2)*sg; bad=[]
    if not np.isclose(mine,res.value,rtol=1e-4): bad.append(("VALUE",mine))
    if not np.isclose(init,res.initial_value,rtol=1e-4): bad.append(("INIT",init,res.initial_value))
    if t.min()<.5-1e-6 or t.max()>40+1e-6 or np.min(np.diff(t))<gap-1e-5: bad.append("INFEAS")
    if best[0]>mine*sg+.02*max(1e-9,abs(mine)): bad.append("LOCAL")
    print(it,c,free,obs,"sub" if sub else "",f"gap{gap} base{base} dose{dose} nd{nd} {unit}","init %.5g got %.5g"%(res.initial_value,res.value),np.round(t,2),round(B0,3),"grid %.5g"%(best[0]*sg),np.round(best[1],2),best[2],res.success,bad,flush=True)
    if ONLY:
        x=np.r_[t,B0]; v0=val(x[:-1],x[-1]); n=len(x)
        def ok(x): return x[:-1].min()>=.5 and x[:-1].max()<=40 and np.min(np.diff(x[:-1]))>=max(gap,4e-5)-1e-9 and .01-1e-12<=x[-1]<=2
        for h in (1e-3,1e-2,.05,.2):
            bst=v0
            for d in itertools.product((-1,0,1),repeat=n if dose else n-1):
                y=x+h*np.array(list(d)+([] if dose else [0])); y[:-1]=np.sort(y[:-1])
                if ok(y): bst=max(bst,val(y[:-1],y[-1]))
            print("   step",h,"relative gain available %.2e"%((bst-v0)/abs(v0)))
