"""posterior_draws / predictive_band / sample_posterior against the reported covariance and closed forms."""
import warnings,aquakin,numpy as np,sys
from aquakin import *
warnings.simplefilter("ignore"); print(aquakin.__file__)
F='/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/'; t=np.array([1.,2,3,4])
z=aquakin.load_model_from_file(F+'zero_order_pair.yaml'); r=aquakin.BatchReactor(z,z.default_conditions()); FP=["r1.k1","r2.k2"]; C0=z.default_concentrations()
def pair(s,sd,tr=("none","none"),b=None,obs=None,**k):
    s=np.array(s,float); sd=np.array(sd,float)
    return aquakin.calibrate(r,C0,t[:,None]*s,t,FP,observed_species=["B","D"],loss="nll",sigma=sd*np.sqrt(t@t),transforms=dict(zip(FP,tr)),laplace=True,initial_params=np.array(s),optimizer=OptimizerConfig(bounds=b),**k)
def rep(l,f,m=z,n=20000):
    names=list(f.params_named); d=np.asarray(f.posterior_draws(m,n,seed=1))[:,[m.param_index[k] for k in names]]
    x=np.column_stack([np.log(d[:,i]) if f.transforms_used[k]=="positive_log" else d[:,i] for i,k in enumerate(names)]) if hasattr(f,"transforms_used") else d
    c=np.asarray(f.posterior_cov); sd=np.sqrt(np.diag(c)); e=np.cov(x.T).reshape(c.shape)
    with np.errstate(all="ignore"): print(f"{l:34s} reported sd {sd} drawn sd/reported {np.round(np.sqrt(np.diag(e))/sd,3)} corr rep {np.round((c/np.outer(sd,sd))[0,-1],4)} drawn {np.round((e/np.sqrt(np.outer(np.diag(e),np.diag(e))))[0,-1],4)}",flush=True)
f=pair([1e-3,5e6],[3e-5,2e5]); print([a for a in dir(f) if not a.startswith("__")][:60])
rep("1e-3 beside 5e6",f); rep("1 beside 2",pair([1,2],[.1,.2])); rep("1e-9 beside 1e9",pair([1e-9,1e9],[1e-10,1e8]))
g=pair([1.,2e6],[.1,1e5],("positive_log","none"))
print("log beside 2e6: cov",np.asarray(g.posterior_cov).tolist()); q=np.asarray(g.posterior_draws(z,20000,seed=1)); print(" sd of log k1",np.log(q[:,0]).std(),"right 0.1; sd k2",q[:,1].std(),"right 1e5")
b=pair([.45,2e6],[.05,1e5],b={"r1.k1":(.5,None)}); q=np.asarray(b.posterior_draws(z,20000,seed=1)); print("on bound",b.at_bound,"k1 range",q[:,0].min(),q[:,0].max(),"k2 sd",q[:,1].std(),"right 1e5")
B=f.predictive_band(r,C0,t,n_draw=400,seed=0); i=[z.species_index[s] for s in "BD"]
print("band half width B,D at t=4 / (1.96 sd t)",(np.asarray(B.hi)-np.asarray(B.lo))[-1,i]/2/(4*np.array([3e-5,2e5]))/1.96, "percentiles",B.percentiles)
if len(sys.argv)<2:
    s=sample_posterior(f,r); print("sampler sd ratio",s.params_named["r1.k1"].std()/3e-5,s.params_named["r2.k2"].std()/2e5,"rhat",s.r_hat,"ess",s.ess_bulk)
# correlated, and an exactly unidentified direction: D sees k1+k2 only
def total(C,p): return C[:,z.species_index["B"]:z.species_index["B"]+1]+1e-6*C[:,z.species_index["D"]:z.species_index["D"]+1]
for l,of,tr in [("only k1+1e-6 k2 seen (null)",total,"none"),("same in logs",total,"positive_log")]:
    try:
        n=aquakin.calibrate(r,C0,(t*3.)[:,None],t,FP,observation_fn=total,loss="nll",sigma=.1*np.sqrt(t@t),transforms=dict.fromkeys(FP,tr),laplace=True,initial_params=np.array([1.,2e6])); 
        q=np.asarray(n.posterior_draws(z,20000,seed=1)); print(l,"fit",n.params_named,"std",n.params_named_std,"cov",np.asarray(n.posterior_cov).tolist(),"\n   drawn sum sd",(q[:,0]+1e-6*q[:,1]).std(),"right 0.1 (Laplace: at first order in logs); each",q.std(0))
        if len(sys.argv)<2:
            s=sample_posterior(n,r); w=s.params_named["r1.k1"]+1e-6*s.params_named["r2.k2"]; print("   sampler sum sd",w.std(),"rhat",s.r_hat)
    except Exception as e: print(l,type(e).__name__,str(e)[:300])
