"""Finding 3, own script, plus the profiled quantity on a null direction with two outputs. Outputs Y1 = (a+b) t (4 points), Y2 = b t (40 precise points):
b comes from Y2, so a has about 3 degrees of freedom whether or not its bound is active. Reference: numpy profile + Satterthwaite."""
import os, sys, tempfile, warnings
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("XLA_FLAGS","--xla_cpu_multi_thread_eigen=false")
import numpy as np, jax.numpy as jnp, aquakin
from scipy import stats, optimize
Y="""
model: {name: r3, version: "1", description: "d", references: []}
species:
  - {name: Y1, description: a, units: mg/L, default_concentration: 0.0}
  - {name: Y2, description: c, units: mg/L, default_concentration: 0.0}
conditions:
  - {name: T, description: T, units: K, default: 293.15}
parameters:
  a: {value: 0.5, units: "mg/L/d"}
  q: {value: 1.0, units: "-"}
  b: {value: 1.0, units: "mg/L/d"}
reactions:
  - {name: r1, description: r, rate: "a*q + b", stoichiometry: {Y1: 1}}
  - {name: r2, description: r, rate: "b", stoichiometry: {Y2: 1}}
"""
p=tempfile.mkdtemp()+"/m.yaml"; open(p,"w").write(Y); m=aquakin.load_model_from_file(p)
r=aquakin.BatchReactor(m,m.default_conditions(),settings=aquakin.SolverSettings(rtol=1e-8,atol=1e-10))
t=np.linspace(.1,4,40); i=np.array([9,19,29,39]); x=t[i]; O=aquakin.OptimizerConfig
e=np.array([1.,-1.2,.3,.2]); e=e-x*(e@x)/(x@x); e/=np.sqrt(e@e)   # residual orthogonal to x, unit length
def data(ahat,s):  # best a (unbounded) is ahat; residual SSE of Y1 = s^2
    n=.02*np.random.default_rng(4).standard_normal(40); y2=t+n-t*(t@n)/(t@t); Yo=np.full((40,2),np.nan); Yo[:,1]=y2; Yo[i,0]=(1+ahat)*x+s*e; return Yo
def ref(Yo,lo,nu=3.,r=4/3):
    d=nu*r/2*np.log1p(stats.t.ppf(.975,nu)**2/nu); y1=Yo[i,0]
    def L(a): return optimize.minimize_scalar(lambda b:2*np.log(np.sum((y1-(a+b)*x)**2))+20*np.log(np.sum((Yo[:,1]-b*t)**2)),bounds=(.9,1.1),method="bounded",options=dict(xatol=1e-12)).fun
    ah=optimize.minimize_scalar(L,bounds=(-3,3),method="bounded",options=dict(xatol=1e-10)).x; a0=max(ah,lo) if lo is not None else ah; h=lambda a:L(a)-L(a0)-d
    return round(d,3),(None if a0==lo else round(optimize.brentq(h,a0-3,a0),4),round(optimize.brentq(h,a0,a0+3),4))
def run(tag,ahat,free,who,grid,bounds,lo):
    Yo=data(ahat,.3); kw=dict(loss="nll",sigma="estimate",priors=None,transforms={k:"none" for k in free},initial_params=jnp.array([.5,1.,1.]),optimizer=O(method="gauss_newton",tol=1e-9,bounds=bounds))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); pr=aquakin.profile_likelihood(r,np.zeros(2),Yo,t,free,grid=grid,profile_param=who,**kw)
    print(f"{tag:34s} delta {pr.delta:.3f} ci {tuple(None if c is None else round(c,4) for c in pr.ci)}  RIGHT {ref(Yo,lo)}",sorted({str(x.message)[:150] for x in w}))
if __name__=="__main__":
    run("a inside",.1,["a","b"],"a",np.linspace(-.3,.5,25),None,None)
    run("a on its bound .05",.02,["a","b"],"a",np.linspace(.05,.45,21),{"a":(.05,None)},.05)
    run("a on its bound .05, further",-.03,["a","b"],"a",np.linspace(.05,.45,21),{"a":(.05,None)},.05)
    # a*q seen only: q in 0.9..1.1. Best a*q is .5, so a's right interval is lower/1.1 .. upper/.9
    run("a*q, q in .9..1.1 (scale the RIGHT)",.5,["a","q","b"],"a",np.linspace(.2,.9,29),{"q":(.9,1.1)},None)
