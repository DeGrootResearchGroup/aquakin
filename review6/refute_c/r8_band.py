"""predictive_band after a fit of the rate AND the starting pool. Right: with ic drawn jointly from joint_cov (own Monte Carlo of the closed
form) and by MCMC draws paired with their own ic_draws; and by repeating the experiment (true sampling spread of the fitted curve)."""
from m import *
m=mk(.3); r=aq.BatchReactor(m,aq.SpatialConditions(fields={})); t=np.linspace(.5,9,10); s=.4; rng=np.random.default_rng(11); f=lambda k,a,t:a*np.exp(-k*t)
y=f(.3,8.,t)+s*rng.standard_normal(10)
fit=aq.calibrate(r,[8.,0.],y,t,["r.k"],transforms={"r.k":"positive_log"},observed_species=["P"],loss="nll",sigma=s,free_ic=aq.FreeICConfig(species=["P"]),laplace=aq.LaplaceConfig(include_ic=True))
k,a=fit.params_named["r.k"],fit.ic_named[0]["P"]; te=np.array([1e-9,1.,3.,6.,12.])
hw=lambda c:np.round((np.percentile(c,97.5,0)-np.percentile(c,2.5,0))/2,3)
b=T(lambda:fit.predictive_band(r,fit.C0_fitted[0],te,n_draw=400,observed_species=["P"])); print("joint names",fit.joint_names,"times",te); print("laplace band        ",np.round((b.hi-b.lo)[:,0]/2,3))
z=rng.multivariate_normal(np.log([k,a]),np.asarray(fit.joint_cov),40000); print("right, joint laplace",hw(f(np.exp(z[:,:1]),np.exp(z[:,1:]),te)))
from scipy.optimize import curve_fit
R=np.array([curve_fit(lambda t,k,a:f(k,a,t),t,f(.3,8.,t)+s*rng.standard_normal(10),p0=(.3,8.))[0] for _ in range(3000)]); print("right, repeated expt",hw(f(R[:,:1],R[:,1:],te)))
sm=T(lambda:aq.sample_posterior(fit,r,config=aq.SamplerConfig(n_chains=4,n_draws=500,n_warmup=200,seed=0)))
sb=T(lambda:fit.predictive_band(r,fit.C0_fitted[0],te,draws=sm.draws,observed_species=["P"])); print("band(draws=samples) ",np.round((sb.hi-sb.lo)[:,0]/2,3)); print("right, MCMC paired  ",hw(f(sm.params_named["r.k"][:,None],np.asarray(sm.ic_draws[0]["P"])[:,None],te)))
f0=aq.calibrate(r,[8.,0.],y,t,["r.k"],transforms={"r.k":"positive_log"},observed_species=["P"],loss="nll",sigma=s,free_ic=aq.FreeICConfig(species=["P"]),laplace=aq.LaplaceConfig(include_ic=False)); b=T(lambda:f0.predictive_band(r,fit.C0_fitted[0],te,n_draw=400,observed_species=["P"])); print("include_ic=False    ",np.round((b.hi-b.lo)[:,0]/2,3))
