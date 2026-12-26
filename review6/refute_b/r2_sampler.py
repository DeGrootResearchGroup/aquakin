"""Finding 2, own script. Independent linear outputs Y1' = a, Y2' = b: exact posterior = (truncated normal for a) x (normal for b).
a's own std is 0.01, b's std is `sb`; a's best value lies below its lower bound. `free` one or both."""
import os, sys, tempfile, warnings
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("XLA_FLAGS","--xla_cpu_multi_thread_eigen=false")
import numpy as np, jax.numpy as jnp, aquakin
from scipy import stats
Y="""
model: {name: r2, version: "1", description: "d", references: []}
species:
  - {name: Y1, description: a, units: mg/L, default_concentration: 0.0}
  - {name: Y2, description: c, units: mg/L, default_concentration: 0.0}
conditions:
  - {name: T, description: T, units: K, default: 293.15}
parameters:
  a: {value: 0.6, units: "mg/L/d"}
  b: {value: 1.0, units: "mg/L/d"}
reactions:
  - {name: r1, description: r, rate: "a", stoichiometry: {Y1: 1}}
  - {name: r2, description: r, rate: "b", stoichiometry: {Y2: 1}}
"""
p=tempfile.mkdtemp()+"/m.yaml"; open(p,"w").write(Y); m=aquakin.load_model_from_file(p)
r=aquakin.BatchReactor(m,m.default_conditions()); t=np.array([1.,2,3,4]); S=np.sqrt(t@t); q=[.025,.5,.975]
def case(sb,free=("a","b"),tr="none",n=1000,ahat=.49,lo=.5,sa=.01,prior="transformed"):
    # exact data: least-squares slopes are ahat and 1.0*B exactly
    B=1. if tr!="none" else max(1.,20*sb); Yo=np.stack([ahat*t,B*t],1); sig=np.array([sa*S,sb*S])
    kw=dict(loss="nll",priors=None,transforms={k:tr for k in free},optimizer=aquakin.OptimizerConfig(bounds={"a":(lo,None)}))
    p0=jnp.array([max(lo*1.2,.6),B*1.1]) ; sp=["Y1","Y2"]
    if len(free)==1: Yo,sig,sp=Yo[:,:1],sig[:1],["Y1"]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fit=aquakin.calibrate(r,np.zeros(2),Yo,t,list(free),initial_params=p0,sigma=sig,observed_species=sp,**kw)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: s=aquakin.sample_posterior(fit,r,config=aquakin.SamplerConfig(n_draws=n,n_warmup=500),prior_space="physical")
        except Exception as e: print(f"free {free} {tr} at_bound {fit.at_bound}: RAISED {type(e).__name__}: {e}"); return
    print(f"free {free} {tr} sa {sa} sb {sb} n {n} at_bound {fit.at_bound} rhat { {k:round(v,3) for k,v in s.r_hat.items()} } ess { {k:round(float(v)) for k,v in s.ess_bulk.items()} } acc {np.round(s.acceptance_rate,3)} warnings {[str(x.message)[:80] for x in w]}")
    A=stats.truncnorm((lo-ahat)/sa,np.inf,loc=ahat,scale=sa)
    print("   a got",np.quantile(s.params_named["a"],q).round(5),"right",A.ppf(q).round(5))
    if len(free)>1: print("   b got",np.quantile(s.params_named["b"],q).round(4),"right",stats.norm(B,sb).ppf(q).round(4))
if __name__=="__main__":
    case(.1,("a",)); case(.01); case(.1); case(1.); case(10.); case(10.,n=10000); case(.0001); case(.1,tr="positive_log")
    case(.1,ahat=.51)   # control: best value inside
