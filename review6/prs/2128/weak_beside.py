"""Two rates, k1 left on its lower bound by a fit whose data say little about it, k2 fitted normally. Sampled at default settings.
B = k1 t, D = k2 t; noise is sd*sqrt(sum t^2), so the likelihood of each k is exactly normal(slope, sd) and k1, k2 are independent.
RIGHT: quantiles of k2's own density (flat in log k2), by a sum over 1e6 points. 'cure' as an argument: step = min(1/sqrt(H), 1/|slope|, width of the box)."""
import sys,warnings,aquakin,numpy as np
from aquakin import OptimizerConfig,SamplerConfig,sample_posterior
import aquakin.integrate.calibration.sampling as Z
print(aquakin.__file__)
m=aquakin.load_model_from_file('/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/zero_order_pair.yaml'); r=aquakin.BatchReactor(m,m.default_conditions()); t=np.array([1.,2,3,4]); FP=["r1.k1","r2.k2"]
for nm,s1,sd1,b1 in [("k1 weakly known, bounds 1 to 2",.5,10.,(1.,2.)),("k1 best far below its bound",.2,.01,(.5,5.))]:
    s=np.array([s1,2.]); sd=np.array([sd1,.5]); fit=aquakin.calibrate(r,m.default_concentrations(),t[:,None]*s,t,FP,observed_species=["B","D"],loss="nll",sigma=sd*np.sqrt(t@t),transforms=dict.fromkeys(FP,"positive_log"),laplace=True,optimizer=OptimizerConfig(bounds={"r1.k1":b1}))
    if "cure" in sys.argv:
        o=Z._proposal_covariance
        def new(res,o=o,g=b1[0]*(b1[0]-s1)/sd1**2,w=np.log(b1[1]/b1[0])): c=o(res); c[0,0]=min(c[0,0],g**-2,w*w); return c
        Z._proposal_covariance=new
    g=np.linspace(np.log(.02),np.log(9),10**6); p=np.exp(-.5*((np.exp(g)-2)/.5)**2); c=np.cumsum(p)/p.sum(); R=np.exp(np.interp([.05,.5,.95],c,g))
    print(nm,"| on bound:",fit.at_bound,"\n   k2 RIGHT 5/50/95 %",np.round(R,3))
    for seed in (0,1,2):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); q=sample_posterior(fit,r,config=SamplerConfig(seed=seed))
        k=q.params_named["r2.k2"]; print("   k2 GOT   5/50/95 %",np.round(np.quantile(k,[.05,.5,.95]),3),"R-hat k1 %.2f k2 %.2f ess k2 %.0f"%(*q.r_hat.values(),q.ess_bulk["r2.k2"]),"warnings",[str(x.message)[:70] for x in w])
    if "cure" in sys.argv: Z._proposal_covariance=o
