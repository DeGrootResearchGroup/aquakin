"""Sampler against brute-force grid integration of the posterior (2-D / 3-D), the density written in numpy from the closed-form solution."""
from common import *
import itertools
m=load(CHAIN); r=reactor(m,1e-8,1e-11)
t=np.array([.5,1,2,3,5,8.]); rng=np.random.default_rng(3); sg=np.array([.08,.06])
Y=chain(.5,.2,.6,1.,0.,t)+sg*rng.standard_normal((6,2)); Y[1,1]=np.nan
C0=np.array([1.,0.]); ok=~np.isnan(Y)
true=dict(k1=.5,k2=.2,f=.6)
def T(p,tr): return dict(none=lambda x:x,positive_log=np.log,logit=lambda x:np.log(x/(1-x)))[tr](p)
def I(u,tr): return dict(none=lambda x:x,positive_log=np.exp,logit=lambda x:1/(1+np.exp(-x)))[tr](u)
def dI(p,tr): return dict(none=lambda x:0*x+1,positive_log=lambda x:x,logit=lambda x:x*(1-x))[tr](p)
def logpost(grids,free,trs,sig,pri,space,ic):
    U=np.meshgrid(*grids,indexing="ij"); P={n:I(u,tr) for n,u,tr in zip(free,U,trs)}
    k1=P.get("k1",.5)[...,None]if "k1" in P else .5; k2=P["k2"][...,None] if "k2" in P else .2; f=P["f"][...,None] if "f" in P else .6
    A0=np.exp(U[-1])[...,None] if ic else 1.
    A=A0*np.exp(-k1*t); B=f*k1*A0/(k2-k1)*(np.exp(-k1*t)-np.exp(-k2*t))
    sse=[np.sum((M[...,ok[:,j]]-Y[ok[:,j],j])**2,-1) for j,M in enumerate((np.broadcast_to(A,B.shape),B))]
    n=ok.sum(0)
    lp=-sum(s/2/sg[j]**2 for j,s in enumerate(sse)) if sig=="known" else -sum(n[j]/2*np.log(s) for j,s in enumerate(sse))
    for q,(mu,sd) in pri.items(): lp=lp-.5*((P[q]-mu)/sd)**2
    if ic: lp=lp-.5*(U[-1]/ic)**2
    if space=="physical":
        for n_,tr in zip(free,trs): lp=lp+np.log(np.abs(dI(P[n_],tr)))
    return lp,P,U
cases=[
 (["k1","k2"],["positive_log","positive_log"],"known",{}, "transformed",None,{}),
 (["k1","k2"],["positive_log","positive_log"],"known",{}, "physical",None,{}),
 (["k1","k2"],["none","none"],"estimate",{}, "transformed",None,{"k1":(1e-4,5.),"k2":(1e-4,5.)}),
 (["k2","f"],["positive_log","logit"],"known",{}, "physical",None,{}),
 (["k2","f"],["positive_log","logit"],"estimate",{"f":(.5,.1)}, "transformed",None,{"k2":(.01,2.)}),
 (["k2","f"],["none","logit"],"known",{"k2":(.3,.05)}, "physical",None,{"k2":(1e-3,.24)}),
 (["k1"],["positive_log"],"known",{}, "transformed",.05,{}),
 (["k1","k2"],["positive_log","none"],"known",{"k1":(.6,.05)}, "physical",.1,{"k2":(.001,3)}),
]
for free,trs,sig,pri,space,ic,bnd in cases:
    kw=dict(free_ic=aquakin.FreeICConfig(["A"],prior_log_std=ic)) if ic else {}
    f,w=quiet(aquakin.calibrate,r,C0,Y,t,free,loss="nll",sigma=sg if sig=="known" else "estimate",transforms=dict(zip(free,trs)),
        priors=aquakin.PriorConfig(extra=pri) if pri else None, optimizer=aquakin.OptimizerConfig(method="gauss_newton",tol=1e-10,bounds=bnd),
        laplace=aquakin.LaplaceConfig(method="gauss_newton",include_ic=bool(ic)),**kw)
    s,w2=quiet(aquakin.sample_posterior,f,r,config=aquakin.SamplerConfig(n_draws=2500,n_warmup=400,seed=5),prior_space=space)
    names=free+(["A0"] if ic else [])
    ch=s.chains.reshape(-1,s.chains.shape[2])
    grids=[]
    for i,n in enumerate(names):
        lo,hi=ch[:,i].min(),ch[:,i].max(); pad=.6*(hi-lo); lo-=pad;hi+=pad
        if n in bnd:
            b0,b1=[T(x,trs[i]) for x in bnd[n]]; lo,hi=max(lo,b0),min(hi,b1)
        N=161 if len(names)==3 else 601
        e=np.linspace(lo,hi,N+1); grids.append((e[1:]+e[:-1])/2)
    lp,P,U=logpost(grids,free,trs,sig,pri,space,ic); W=np.exp(lp-lp.max()); W/=W.sum()
    print("\n",free,trs,sig,"prior",pri,space,"ic",ic,"bounds",bnd, "acc",s.acceptance_rate.round(2),w[:1])
    for i,n in enumerate(names):
        g=grids[i]; mw=W.sum(tuple(j for j in range(len(names)) if j!=i)); mu=(g*mw).sum(); sd=np.sqrt((mw*(g-mu)**2).sum()); cdf=np.cumsum(mw)
        qs=np.interp([.025,.5,.975],cdf-mw/2,g); x=ch[:,i]; nm=s.coordinate_names[i]; ess=s.ess_bulk[nm]
        lap=np.sqrt(np.diag(np.asarray(f.joint_cov if ic else f.posterior_cov)))[i]
        print(f"  {n:3s} mean z={(x.mean()-mu)/(sd/np.sqrt(ess)):+.2f} sd ratio {x.std()/sd:.3f} q got {np.quantile(x,[.025,.5,.975]).round(4)} right {qs.round(4)} ess {ess:.0f} rhat {s.r_hat[nm]:.3f} laplace sd/right {lap/sd:.3f}")
