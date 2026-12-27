import warnings; warnings.simplefilter("ignore")
import aquakin,numpy as np,jax.numpy as jnp,tempfile,yaml,sys
from aquakin.plant import *
print(aquakin.__file__)
def tr(n,f):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: r=f()
        except Exception as e: r=f"{type(e).__name__}: {str(e)[:330]}"
    print(n,"|",r,"| WARN "+"; ".join(str(w.message)[:200] for w in W if "unclosed" not in str(w.message)) if W else "",flush=True)
# fits with a decay
y="model: {name: dk}\nspecies: [{name: A, units: g/m3, default_concentration: 10.0}]\nparameters: {k: {value: 0.8, units: 1/d}}\nreactions: [{name: r, rate: \"k*[A]\", stoichiometry: {A: -1}}]\n"
f=tempfile.mktemp(suffix=".yaml"); open(f,"w").write(y); m=aquakin.load_model_from_file(f); R=aquakin.BatchReactor(m,m.default_conditions()); pn=m.parameters[0]; C0=jnp.array([10.])
def fit(n,**k):
    t=np.linspace(.2,3,n); o=10*np.exp(-.8*t)*(1+.05*np.random.default_rng(1).normal(size=n)); return aquakin.calibrate(R,C0,jnp.asarray(o),jnp.asarray(t),[pn],observed_species=["A"],loss="nll",laplace=True,priors=None,**k)
def lse(n,p):
    r=fit(n,sigma="estimate"); return float(r.params_named_std[pn])
tr("std sigma=estimate n=6, 1 parameter",lambda:lse(6,1))
def pt():
    t=np.linspace(.2,3,12); sg=np.linspace(.05,1.5,12); o=10*np.exp(-.8*t)+sg*np.random.default_rng(3).normal(size=12); r=aquakin.calibrate(R,C0,jnp.asarray(o),jnp.asarray(t),[pn],observed_species=["A"],loss="nll",laplace=True,priors=None,sigma=jnp.asarray(sg))
    from scipy.optimize import minimize_scalar; k=minimize_scalar(lambda k:np.sum((o-10*np.exp(-k*t))**2/sg**2),bounds=(.1,3),method="bounded").x; J=-t*10*np.exp(-k*t)
    return f"{r.params_named[pn]:.4f} +- {r.params_named_std[pn]:.4f} exact {k:.4f} +- {np.sum(J**2/sg**2)**-.5:.4f}"
tr("sigma per time",pt)
tr("C0 integers",lambda:aquakin.calibrate(R,np.array([10]),jnp.asarray(12*np.exp(-.8*np.linspace(0,3,8))),jnp.linspace(0,3,8),[pn],observed_species=["A"],free_ic=aquakin.FreeICConfig(species=["A"])).__dict__.get("C0_fitted"))

y2=y.replace("name: dk","name: dk2").replace("species: [{name: A, units: g/m3, default_concentration: 10.0}]","species: [{name: A, units: g/m3, default_concentration: 10.0}, {name: B, units: g/m3, default_concentration: 0.0}]").replace("parameters: {k: {value: 0.8, units: 1/d}}","parameters: {k: {value: 0.8, units: 1/d}, Y: {value: 0.6, units: '-'}}").replace("{A: -1}","{A: -1, B: Y}")
f=tempfile.mktemp(suffix=".yaml"); open(f,"w").write(y2); m2=aquakin.load_model_from_file(f); R2=aquakin.BatchReactor(m2,m2.default_conditions()); P2=list(m2.parameters)
def two(n):
    t=np.linspace(.2,3,n); o=6*(1-np.exp(-.8*t))*(1+.03*np.random.default_rng(1).normal(size=n)); kw=dict(observed_species=["B"],loss="nll",sigma="estimate")
    r=aquakin.calibrate(R2,jnp.array([10.,0.]),jnp.asarray(o),jnp.asarray(t),P2,laplace=True,priors=None,**kw); q=aquakin.profile_likelihood(R2,jnp.array([10.,0.]),jnp.asarray(o),jnp.asarray(t),P2,profile_param=P2[0],grid=np.linspace(.4,1.4,21),priors=None,**kw)
    return [float(r.params_named[p]) for p in P2],[float(r.params_named_std[p]) for p in P2],"delta",getattr(q,"delta",None),"ci",q.ci
for n in (6,40): tr(f"two parameters, n={n}",lambda:two(n))
from aquakin.utils.composition import composition_table
for a in (("adm1",),(aquakin.load_model("adm1"),)): tr("composition_table",lambda:{s:composition_table(*a)[s] for s in ("S_IN","S_IC","S_aa")})
def prof(pr):
    t=np.linspace(.2,3,8); o=10*np.exp(-.8*t)*(1+.05*np.random.default_rng(1).normal(size=8)); q=aquakin.profile_likelihood(R,C0,jnp.asarray(o),jnp.asarray(t),[pn],profile_param=pn,grid=np.linspace(.5,1.8,41),observed_species=["A"],loss="nll",sigma=.5,priors=pr); return q.mle,q.ci
tr("profile no prior",lambda:prof(None)); tr("profile, prior 1.5+-.05",lambda:prof(aquakin.PriorConfig(extra={pn:(1.5,.05)})) if "use_model_priors" in aquakin.PriorConfig.__dataclass_fields__ else prof(aquakin.PriorConfig(extra={pn:(1.5,.05)})))
def pr2(p):
    t=np.linspace(.2,3,10); o=6*(1-np.exp(-.8*t))*(1+.03*np.random.default_rng(1).normal(size=10)); q=aquakin.profile_likelihood(R2,jnp.array([10.,0.]),jnp.asarray(o),jnp.asarray(t),P2,profile_param=P2[0],grid=np.linspace(.5,1.6,23),observed_species=["B"],loss="nll",sigma=.2,priors=p); return float(q.mle),q.ci
tr("PROFILE no prior",lambda:pr2(None)); tr("PROFILE prior k 1.3+-.05",lambda:pr2(aquakin.PriorConfig(extra={P2[0]:(1.3,.05)})))
