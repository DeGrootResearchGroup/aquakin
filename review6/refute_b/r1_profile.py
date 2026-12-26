"""Finding 1, own script. dA/dt = -k*q*A + d; C' = g. Only A observed (one output), so only the product k*q, and never g, is seen.
Reference: scipy on the closed form; threshold from the textbook t with N - rank degrees of freedom."""
import os, sys, tempfile, warnings
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("XLA_FLAGS","--xla_cpu_multi_thread_eigen=false")
import numpy as np, jax.numpy as jnp, aquakin
from scipy import stats, optimize
Y="""
model: {name: r1, version: "1", description: "d", references: []}
species:
  - {name: A, description: a, units: mg/L, default_concentration: 5.0}
  - {name: C, description: c, units: mg/L, default_concentration: 0.0}
conditions:
  - {name: T, description: T, units: K, default: 293.15}
parameters:
  k: {value: 0.6, units: "1/d"}
  q: {value: 1.0, units: "-"}
  d: {value: 0.5, units: "mg/L/d"}
  g: {value: 1.0, units: "mg/L/d"}
reactions:
  - {name: decay, description: r, rate: "k*q*[A]", stoichiometry: {A: -1}}
  - {name: source, description: r, rate: "d", stoichiometry: {A: 1}}
  - {name: other, description: r, rate: "g", stoichiometry: {C: 1}}
"""
p=tempfile.mkdtemp()+"/m.yaml"; open(p,"w").write(Y); m=aquakin.load_model_from_file(p)
r=aquakin.BatchReactor(m,m.default_conditions(),settings=aquakin.SolverSettings(rtol=1e-7,atol=1e-9)); C0=np.array([5.,0.])
t=np.array([.5,1.5,3,5,7,10.]); f=lambda K,d:5*np.exp(-K*t)+d/K*(1-np.exp(-K*t))
obs=f(.6,.5)+.12*np.random.default_rng(11).standard_normal(6); N=6
def thr(p): return N/2*np.log1p(stats.t.ppf(.975,N-p)**2/(N-p))
sse=lambda K,d:np.sum((f(K,d)-obs)**2)
def prof(which):
    inner=(lambda x:optimize.minimize_scalar(lambda y:sse(x,y),bounds=(1e-4,5),method="bounded",options=dict(xatol=1e-8)).fun) if which=="k" else (lambda x:optimize.minimize_scalar(lambda y:sse(y,x),bounds=(1e-3,5),method="bounded",options=dict(xatol=1e-8)).fun)
    lo,hi=(.2,1.6) if which=="k" else (.01,1.5)
    o=optimize.minimize_scalar(inner,bounds=(lo,hi),method="bounded",options=dict(xatol=1e-10)); h=lambda x:N/2*np.log(inner(x)/o.fun)-thr(2)
    return [round(float(optimize.brentq(h,a,b)),4) if h(a)*h(b)<0 else None for a,b in ((lo,o.x),(o.x,hi))]
ref={w:prof(w) for w in "kd"}; print("right: delta",round(thr(2),4),"k",ref["k"],"d",ref["d"])
def run(tag,free,who,grid,**kw):
    opt=dict(loss="nll",sigma="estimate",observed_species=["A"],priors=None,transforms={n:"positive_log" for n in free}); opt.update(kw)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: pr=aquakin.profile_likelihood(r,C0,opt.pop("obs",obs),t,free,grid=grid,profile_param=who,**{"optimizer":aquakin.OptimizerConfig(method="gauss_newton",tol=1e-8),**opt})
        except Exception as e: print(tag,"RAISED",type(e).__name__,str(e)[:200]); return
    print(f"{tag:52s} delta {pr.delta:.4f} ci {tuple(None if c is None else round(c,4) for c in pr.ci)} span of rise {np.nanmax(pr.delta_loss):.3g}",[str(x.message)[:110] for x in w])
gk=np.linspace(.36,.84,17); gd=np.linspace(.1,.74,17)
sel=sys.argv[1:] or list("abcdefgh")
O=aquakin.OptimizerConfig
if "a" in sel: run("a control k,d; profile k",["k","d"],"k",gk)
if "b" in sel: run("b unseen g beside; profile k",["k","d","g"],"k",gk)
if "c" in sel: run("c confounded k*q nuisance; profile d",["k","q","d"],"d",gd)
if "C" in sel: run("C same without q",["k","d"],"d",gd)
if "d" in sel: run("d profile k, one of the confounded pair",["k","q","d"],"k",gk)
if "e" in sel: run("e same, q bounded to 0.9..1.1",["k","q","d"],"k",gk,optimizer=O(method="gauss_newton",tol=1e-8,bounds={"q":(.9,1.1)}))
P=aquakin.PriorConfig(extra={"g":(1.,.2)})
if "f" in sel: run("f unseen g with a prior; profile k",["k","d","g"],"k",gk,priors=P)
two=np.stack([obs,np.arange(6)*0+1.*t+.1*np.random.default_rng(3).standard_normal(6)],1)
if "g" in sel: run("g two outputs, confounded nuisance; profile d",["k","q","d","g"],"d",gd,obs=two,observed_species=["A","C"])
if "h" in sel: run("h two outputs, profile k of confounded pair",["k","q","d","g"],"k",gk,obs=two,observed_species=["A","C"])
