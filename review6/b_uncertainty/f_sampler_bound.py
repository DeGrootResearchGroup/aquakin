"""A one-parameter fit that ends on a bound: sample_posterior proposes steps of size zero, so every draw is the bound."""
from common import *
m=load(CHAIN); r=reactor(m,1e-6,None); t=np.array([1.,2,4,8]); C0=np.array([1.,0.])
Y=np.exp(-.5*t)+.05*np.random.default_rng(0).standard_normal(4)
for free,bnd in ((["k1"],{"k1":(.01,.45)}),):
    YY=Y if len(free)==1 else np.stack([Y,chain(.5,.2,.6,1.,0.,t)[:,1]],1)
    f,w=quiet(aquakin.calibrate,r,C0,YY,t,free,observed_species=["A"] if len(free)==1 else ["A","B"],loss="nll",sigma=.05,transforms={n:"positive_log" for n in free},optimizer=aquakin.OptimizerConfig(bounds=bnd))
    try: s,w2=quiet(aquakin.sample_posterior,f,r,config=aquakin.SamplerConfig(n_draws=1500,n_warmup=500))
    except Exception as e: print(free,f.at_bound,"RAISES",type(e).__name__,e); continue
    print(free,"at_bound",f.at_bound,"warnings",w2,"r_hat",s.r_hat,"ess",s.ess_bulk,"acc",s.acceptance_rate)
    gs=[np.linspace(np.log(bnd[n][0]),np.log(bnd[n][1]),4001 if len(free)==1 else 500) for n in free]
    G=np.meshgrid(*gs,indexing="ij"); k1=np.exp(G[0])[...,None]; L=-np.sum((np.exp(-k1*t)-(Y))**2,-1)/2/.05**2
    if len(free)==2:
        k2=np.exp(G[1])[...,None]; B=.6*k1/(k2-k1+1e-12)*(np.exp(-k1*t)-np.exp(-k2*t)); L=L-np.sum((B-YY[:,1])**2,-1)/2/.05**2
    W=np.exp(L-L.max()); W/=W.sum()
    for i,n in enumerate(free):
        c=np.cumsum(W.sum(tuple(j for j in range(len(free)) if j!=i)))
        print("  ",n,"2.5/50/97.5 % got",np.quantile(s.params_named[n],[.025,.5,.975]).round(4),"right",np.exp(np.interp([.025,.5,.975],c,gs[i])).round(4))
