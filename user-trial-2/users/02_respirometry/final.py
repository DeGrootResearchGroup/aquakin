"""Respirometry: muH, KS, Y_H from the acetate OUR record. Run from this folder: python final.py"""
from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, warnings
rng=np.random.default_rng(0)
gn=aquakin.LaplaceConfig(method="gauss_newton",include_ic=True)
kw=dict(observation_fn=our_fn,time_unit="min",loss="nll",sigma=0.6,laplace=gn,optimizer=aquakin.OptimizerConfig(use_model_bounds=False))
chi2=lambda f:2*(f.loss-len(our)*np.log(.6))
# 1. trust S0=60 and XB_H=310
f1=aquakin.calibrate(r,C0(60,310),our,t,["muH","KS","Y_H"],initial_params=P(kh=0.,muH=1.2,KS=6.,Y_H=.4),**kw)
# 2. trust XB_H=310 only
f2=aquakin.calibrate(r,C0(119,310),our,t,["muH","KS","Y_H"],initial_params=P(kh=0.,KS=20.),free_ic=aquakin.FreeICConfig(["SS"],bounds=(1,2000)),**kw)
for n,f in (("S0=60, X0=310 fixed",f1),("X0=310 fixed, S0 fitted",f2)):
    print(n,f.converged,"chi2=%.1f"%chi2(f),f.params_named,f.params_named_std,f.ic_named)
    rep=aquakin.identifiability(f); print(rep.names); print(np.round(rep.correlation,2))
# 3. X0 = 310 +- 15 %: posterior of what OUR determines (Y_H=.67 is only a label here), then mapped with X0
f3=aquakin.calibrate(r,C0(119,302),our,t,["muH","KS"],initial_params=P(kh=0.,muH=4.4,KS=20.),free_ic=aquakin.FreeICConfig(["SS","XB_H"],bounds=(1,2000)),**kw)
S=aquakin.sample_posterior(f3,r,config=aquakin.SamplerConfig(n_draws=3000,n_warmup=1000,seed=1)); print("r_hat",S.r_hat)
mu=np.asarray(S.params_named["muH"]); s0=.33*np.asarray(S.ic_draws[0]["SS"]).ravel(); k=.33*np.asarray(S.params_named["KS"]); w=.33/.67*np.asarray(S.ic_draws[0]["XB_H"]).ravel()
x=310*np.exp(.15*rng.standard_normal(mu.size)); Y=x/(x+w); K=k/(1-Y)
for n,v in (("muH 1/d",mu),("KS mgCOD/L",K),("Y_H",Y),("S0 implied",s0/(1-Y)),("(1-Y)S0 mgO2/L",s0),("(1-Y)KS",k),("KS/S0",k/s0)):
    print(f"{n:16s} {np.median(v):7.3f} sd {v.std():.3f}  95% {np.percentile(v,2.5):.3f} to {np.percentile(v,97.5):.3f}")
print("correlation muH, KS, Y_H\n",np.corrcoef([mu,K,Y]).round(2))
# plot
tt=np.linspace(0,150,151); fig,(a,b)=plt.subplots(2,1,figsize=(7,6.5),sharex=True,height_ratios=[3,1])
a.errorbar(t,our,.6,fmt="o",ms=4,color="0.3",label="data (±0.6)")
for f,c,l in ((f2,"C0","XB_H=310, S0 fitted (122): Y_H=0.68"),(f1,"C1","S0=60, XB_H=310: Y_H=0.35")):
    c0=C0(60.,310.) if f is f1 else f.C0_fitted[0] if isinstance(f.C0_fitted,(list,tuple)) else jnp.asarray(f.C0_fitted).reshape(-1)
    y=lambda te:np.array([float(our_fn(C,f.params)) for C in r.solve(c0,(0.,float(te[-1])),te,params=f.params,time_unit="min").C])
    a.plot(tt,y(tt),c,label=l); b.plot(t,our-y(t),"o-",ms=3,color=c,lw=.7)
a.set_ylabel("exogenous OUR, mg O2/L/h");a.legend();b.axhline(0,color="k",lw=.6);b.set_ylabel("data - fit");b.set_xlabel("time after spike, min")
fig.tight_layout();fig.savefig("fit.png",dpi=130)
