"""The plant sampler's density against the reactor's at the same points, and seeded draws with long chains."""
import re
s=open("sweep_plant.py").read().split("for sig,pri,ic,tr in")[0]; exec(s)
from aquakin.integrate.calibration.sampling import _log_density
for sig,pri,ic,tr in (("known",{},None,"positive_log"),("estimate",{"k2":(.35,.03)},.1,"none")):
    opt=aquakin.OptimizerConfig(method="gauss_newton",tol=1e-11); lap=aquakin.LaplaceConfig(method="gauss_newton",include_ic=bool(ic))
    P=lambda pre:aquakin.PriorConfig(extra={pre+k:v for k,v in pri.items()}) if pri else None; a=dict(loss="nll",sigma=sg if sig=="known" else "estimate",optimizer=opt,laplace=lap)
    fr=quiet(aquakin.calibrate,br,C0,Y,t,["k1","k2"],priors=P(""),transforms={n:tr for n in("k1","k2")},free_ic=aquakin.FreeICConfig(["A"],prior_log_std=ic) if ic else None,**a)[0]
    fp=quiet(pl.calibrate,Y,t,N,priors=P("chain."),transforms={n:tr for n in N},free_ic=aquakin.FreeICConfig(["tank.A"],prior_log_std=ic) if ic else None,target="tank",observed_channels=["A","B"],integrator=integ,**a)[0]
    d=[jax.jit(_log_density(f._fit_record.problem,f._fit_record.forward_model,"physical")) for f in(fr,fp)]
    th=fr._fit_record.theta_map; q=[th+.05*np.random.default_rng(i).standard_normal(len(th)) for i in range(5)]
    v=np.array([[float(x(z)) for z in q] for x in d]); print(sig,"density differences reactor vs plant",np.abs(v[0]-v[1]).max(),"range",np.ptp(v[0]))
    c=aquakin.SamplerConfig(n_chains=2,n_draws=800,n_warmup=300)
    A=quiet(aquakin.sample_posterior,fr,br,config=c)[0]; B=quiet(pl.sample_posterior,fp,config=c)[0]
    for S in(A,B): print("   mean",S.chains.mean((0,1)).round(4),"sd",S.chains.std((0,1)).round(4),"rhat",[round(x,3) for x in S.r_hat.values()],"ess",[round(x) for x in S.ess_bulk.values()])
