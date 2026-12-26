"""Draws of sample_posterior against the exact posterior (each rate's is separable; grid of 1e6 points in the sampled coordinate).
B = k1 t, D = k2 t seen with noise sd*sqrt(sum t^2): the likelihood of k is N(slope, sd) exactly."""
import sys,time,warnings,aquakin,numpy as np
from aquakin import OptimizerConfig,PriorConfig,SamplerConfig,sample_posterior
S='/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/zero_order_pair.yaml'
print(aquakin.__file__); m=aquakin.load_model_from_file(S); r=aquakin.BatchReactor(m,m.default_conditions()); t=np.array([1.,2,3,4]); warnings.simplefilter("ignore")
print("defaults",m.default_parameters())
N="none";P="positive_log";L="logit"
# name: per rate (slope, sd, transform, (lo,hi), prior)
C={
"lower":[(.49,.01,N,(.5,None),None)], "upper":[(3.,.2,N,(None,2.8),None)], "log_lower":[(.3,.1,P,(.5,5.),None)], "log_upper":[(3.,.3,P,(.1,2.8),None)],
"far_out":[(.2,.01,N,(.5,None),None)],
"two_bounds":[(.49,.01,N,(.5,None),None),(300.,20.,N,(None,280.),None)],
"two_bounds_log":[(.4,.05,P,(.5,9.),None),(300.,20.,P,(1.,280.),None)],
"prior":[(.45,.05,N,(.5,None),(.48,.03)),(200.,10.,N,None,None)],
"prior_log":[(.45,.05,P,(.5,3.),(.48,.03)),(2.,.4,P,None,None)],
"far_beside":[(.2,.01,P,(.5,5.),None),(2.,.5,P,None,None)],
"far_beside_none":[(.2,.01,N,(.5,5.),None),(200.,10.,N,None,None)],
"weak3":[(.9,3.,P,(1.,2.),None),(2.,.5,P,None,None)],
"weak10":[(.5,10.,P,(1.,2.),None),(2.,.5,P,None,None)],
"weak30":[(.5,30.,P,(1.,2.),None),(2.,.5,P,None,None)],
"weak300":[(.5,300.,P,(1.,2.),None),(2.,.5,P,None,None)],
"weak10_none":[(.5,10.,N,(1.,2.),None),(2.,.5,N,None,None)],
"weak300_none":[(.5,300.,N,(1.,2.),None),(2.,.5,N,None,None)],
"interior":[(.8,.05,P,(.5,3.),None),(2.,.4,N,None,None)],
}
cfg=SamplerConfig(seed=int(sys.argv[2]) if len(sys.argv)>2 else 0)
FP=["r1.k1","r2.k2"]; to={N:lambda k:k,P:np.log}; fr={N:lambda x:x,P:np.exp}
for c in (sys.argv[1].split(",") if len(sys.argv)>1 and sys.argv[1]!="all" else C):
    q=C[c]; n=len(q); fp=FP[:n]
    try:
        fit=aquakin.calibrate(r,m.default_concentrations(),t[:,None]*np.array([x[0] for x in q]),t,fp,observed_species=["B","D"][:n],loss="nll",sigma=np.array([x[1] for x in q])*np.sqrt(t@t),
          transforms={f:x[2] for f,x in zip(fp,q)},laplace=True,optimizer=OptimizerConfig(bounds={f:x[3] for f,x in zip(fp,q) if x[3]}),priors=PriorConfig(extra={f:x[4] for f,x in zip(fp,q) if x[4]}))
        t0=time.time(); s=sample_posterior(fit,r,config=cfg)
        for j,(f,x) in enumerate(zip(fp,q)):
            lo,hi=x[3] or (None,None); T=to[x[2]]; w=1/np.sqrt(1/x[1]**2+(1/x[4][1]**2 if x[4] else 0))
            a=lo if lo is not None else (1e-3*x[0] if x[2]==P else x[0]-12*x[1]); b=hi if hi is not None else max(x[0],a)+12*x[1]
            g=np.linspace(T(a),T(b),1000001); k=fr[x[2]](g); lp=-.5*((k-x[0])/x[1])**2-(.5*((k-x[4][0])/x[4][1])**2 if x[4] else 0); p=np.exp(lp-lp.max()); cd=np.cumsum(p); cd/=cd[-1]
            z=np.sort(s.params_named[f]); u=np.interp(z,k,cd); ks=np.abs(u-(np.arange(len(u))+.5)/len(u)).max(); e=s.ess_bulk[f]
            print(f"{c:16s}{f} fit {fit.params_named[f]:.4g} {fit.at_bound.get(f,''):6s} q05/50/95 GOT {np.round(np.quantile(z,[.05,.5,.95]),4)} RIGHT {np.round(np.interp([.05,.5,.95],cd,k),4)} rhat {s.r_hat[f]:.3f} ess {e:.0f} KS*sqrt(ess) {ks*np.sqrt(e):.2f} acc {s.acceptance_rate.mean():.2f} first {s.chains[0,0,j]!r} {time.time()-t0:.0f}s",flush=True)
    except Exception as e: print(c,type(e).__name__,str(e)[:300],flush=True)
