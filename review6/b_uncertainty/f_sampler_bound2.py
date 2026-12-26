"""Two rates, neither transformed, one held on its lower bound: the sampler's step in it is the OTHER rate's std, so the chains cannot settle however long they run.
dY1/dt = a (slow, bound 0.02), dY2/dt = b: independent linear outputs, so the exact posterior is a truncated normal times a normal."""
from common import *
ml=load(LINEAR.replace('rate: "b", stoichiometry: {Y1: 1}','rate: "0*b", stoichiometry: {Y1: 1}')); rl=reactor(ml,1e-6,None); t=np.linspace(.5,4,8); rng=np.random.default_rng(1)
Y=np.stack([.01*rng.standard_normal(8),100*t+10*rng.standard_normal(8)],1); X=t@t
f,_=quiet(aquakin.calibrate,rl,np.zeros(2),Y,t,["a","b"],initial_params=jnp.array([.1,90.,1.]),loss="nll",sigma=np.array([.01,10.]),transforms={"a":"none","b":"none"},optimizer=aquakin.OptimizerConfig(method="gauss_newton",bounds={"a":(.02,None)}))
sa=.01/X**.5; ah=t@Y[:,0]/X; a=stats.truncnorm((.02-ah)/sa,np.inf,loc=ah,scale=sa); b=stats.norm(t@Y[:,1]/X,10/X**.5); q=[.025,.5,.975]
print("at_bound",f.at_bound,"\nright  a",a.ppf(q),"b",b.ppf(q))
for n in (1000,4000):
    s,w=quiet(aquakin.sample_posterior,f,rl,config=aquakin.SamplerConfig(n_draws=n,n_warmup=n//2))
    print(n,"draws a",np.quantile(s.params_named["a"],q),"b",np.quantile(s.params_named["b"],q),"\n   r_hat",{k:round(v,2) for k,v in s.r_hat.items()},"ess",{k:round(float(v),1) for k,v in s.ess_bulk.items()},"acc",s.acceptance_rate,"warnings",w)
