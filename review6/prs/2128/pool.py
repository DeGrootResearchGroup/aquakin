"""A->B, k and the pool A0 fitted together (correlated): the pool, or both, on a bound. Right: a 2-D grid of the exact density."""
import warnings,aquakin,numpy as np
from aquakin import *
warnings.simplefilter("ignore"); print(aquakin.__file__)
m=aquakin.load_model_from_file('/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/simple_model.yaml'); r=aquakin.BatchReactor(m,m.default_conditions()); T=np.linspace(1,12,12); K="A_to_B.k"
D=np.exp(-.1*T)+.05*np.random.default_rng(1).normal(size=12)
for l,kb,ab,sig,ps in [("pool upper",(.01,1.),(.6,.9),.05,None),("both",(.12,1.),(.6,.95),.05,None),("both, sigma est",(.12,1.),(.6,.95),"estimate",None),("pool lower, prior",(.01,1.),(1.3,2.),"estimate",.05)]:
    x=np.linspace(*np.log(kb),6001); a=np.linspace(*np.log(ab),601); S=((np.exp(a)[None,:,None]*np.exp(-np.exp(x)[:,None,None]*T)-D)**2).sum(-1)
    c=np.clip(1.,*ab); lp=(-.5*S/sig**2 if sig!="estimate" else -6*np.log(S))-(.5*((a-np.log(c))/ps)**2 if ps else 0)[None,:] if ps else (-.5*S/sig**2 if sig!="estimate" else -6*np.log(S))
    p=np.exp(lp-lp.max()); q=lambda pp,xx:np.round(np.interp([.05,.5,.95],np.cumsum(pp)/pp.sum(),xx),4)
    fit=aquakin.calibrate(r,[1.,0.],D[:,None],T,[K],observed_species=["A"],loss="nll",sigma=sig,transforms={K:"positive_log"},laplace=LaplaceConfig(include_ic=True),optimizer=OptimizerConfig(bounds={K:kb}),free_ic=FreeICConfig(["A"],bounds=ab,prior_log_std=ps))
    for seed in (0,1):
        try:
            s=sample_posterior(fit,r,config=SamplerConfig(seed=seed)); Q=lambda z:np.round(np.quantile(z,[.05,.5,.95]),4)
            print(l,fit.at_bound,"k",Q(s.params_named[K]),"RIGHT",q(p.sum(1),np.exp(x)),"A0",Q(s.ic_draws[0]["A"]),"RIGHT",q(p.sum(0),np.exp(a)),"rhat",[round(v,3) for v in s.r_hat.values()],"ess",[round(v) for v in s.ess_bulk.values()],flush=True)
        except Exception as e: print(l,fit.at_bound,type(e).__name__,str(e)[:200])
