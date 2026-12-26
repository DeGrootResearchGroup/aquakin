"""A one-parameter fit that ends on a bound: sample_posterior proposes steps of size zero, so every draw is the bound."""
from common import *
m=load(CHAIN); r=reactor(m); t=np.array([1.,2,4,8]); C0=np.array([1.,0.])
Y=np.exp(-.5*t)+.05*np.random.default_rng(0).standard_normal(4)
for free,bnd in ((["k1"],{"k1":(.01,.45)}),(["k1","k2"],{"k1":(.01,.45),"k2":(.3,2.)})):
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
# --- a parameter on its bound beside one of a very different size, both untransformed
ml=load(LINEAR); rl=reactor(ml); tt=np.linspace(.5,4,8); rng=np.random.default_rng(1)
for scale in (1.,1e3,1e5):
    YY=np.stack([np.zeros(8),scale*tt],1); w_true=1e-3
    # Y1 = a t + b t with b ~ scale; a small, known to .01, held above 0.02 by its bound (best value -0.0..)
    YL=np.stack([0*tt+.01*rng.standard_normal(8), scale*tt*(1+0*tt)+.1*scale*rng.standard_normal(8)],1)
    fn=lambda C,p: jnp.stack([C[0]-p[1]*0.0-(C[1]/p[2]), C[1]])      # first output: a t alone
    f,w=quiet(aquakin.calibrate,rl,np.zeros(2),YL,tt,["a","b"],observation_fn=fn,initial_params=jnp.array([.1,scale,1.]),loss="nll",sigma=np.array([.01,.1*scale]),transforms={"a":"none","b":"none"},optimizer=aquakin.OptimizerConfig(method="gauss_newton",tol=1e-10,bounds={"a":(.02,None)}))
    try: s,w2=quiet(aquakin.sample_posterior,f,rl,config=aquakin.SamplerConfig(n_draws=1500,n_warmup=500))
    except Exception as e: print("scale",scale,f.at_bound,"RAISES",type(e).__name__,e); continue
    H=(tt**2).sum()/.01**2; a=(tt*YL[:,0]).sum()/(tt**2).sum(); z=stats.truncnorm((.02-a)*H**.5,np.inf,loc=a,scale=H**-.5)
    print("scale",scale,f.at_bound,"a got",np.quantile(s.params_named["a"],[.025,.5,.975]),"right",z.ppf([.025,.5,.975]),"rhat",s.r_hat,"ess",s.ess_bulk,"sd b",s.params_named["b"].std()/scale,"right",.1/np.sqrt((tt**2).sum()))
