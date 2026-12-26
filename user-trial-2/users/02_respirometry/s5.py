from common import *
import time
gn=aquakin.LaplaceConfig(method="gauss_newton",include_ic=True)
wide=aquakin.OptimizerConfig(use_model_bounds=False)
def go(name,free,p,ic,c0,fn=our_fn):
    f=aquakin.calibrate(r,c0,our,t,free,initial_params=p,optimizer=wide,observation_fn=fn,time_unit="min",loss="nll",sigma=0.6,laplace=gn,
      free_ic=aquakin.FreeICConfig(ic,bounds=(1,2000)) if ic else None)
    print("\n#",name,f.converged,"chi2 %.2f"%(2*(f.loss-len(our)*np.log(.6))),{k:(round(v,3),round(f.params_named_std[k],3)) for k,v in f.params_named.items()},
      f.ic_named,f.ic_named_std,flush=True); return f
F=["muH","KS","Y_H"]
# B: full decay+hydrolysis at quasi-steady state, constant baseline subtracted
def B(b):
    return lambda C,p: our_fn(C,p)-b
def C0B(S,X):
    c=C0(S,X); return c.at[m.species_index["XS"]].set(0.00704*X)
b=lambda Y,X:(1-Y)*.92*.62*X/24
go("B Y=.67 pools free",F[:2],P(muH=4.4,KS=20.),["SS","XB_H"],C0B(119.,302.),B(b(.67,302.)))
go("B S0=60 X0=310",F,P(muH=2.,KS=8.,Y_H=.4),None,C0B(60.,310.),B(b(.4,310.)))
go("A bH=.3 Y=.67 pools free",F[:2],P(kh=0.,muH=4.4,KS=20.,bH=.3),["SS","XB_H"],C0(119.,302.))
go("A X0=310, S0 free, Y free",F,P(kh=0.,muH=4.4,KS=20.),["SS"],C0(119.,310.))
g=go("A Y=.67 pools free",F[:2],P(kh=0.,muH=4.4,KS=20.),["SS","XB_H"],C0(119.,302.))
S=aquakin.sample_posterior(g,r,config=aquakin.SamplerConfig(n_draws=6000,n_warmup=1000,seed=1))
print(S.r_hat,S.ess_bulk); print(S.coordinate_names,{k:np.shape(v) for k,v in S.params_named.items()},np.shape(S.ic_draws),type(S.ic_draws))
ic=S.ic_draws
if isinstance(ic,(list,tuple)): ic=ic[0]
print(ic.keys() if isinstance(ic,dict) else np.asarray(ic).reshape(-1,np.shape(ic)[-1])[:2])
np.save("mc_rate.npy",np.stack([np.asarray(S.params_named[k]) for k in ("muH","KS")],1))
import pickle; pickle.dump(jnp.asarray(ic) if not isinstance(ic,dict) else {k:np.asarray(v) for k,v in ic.items()},open("mc_ic.pkl","wb"))
