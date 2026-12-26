"""Shared pieces: small models with closed forms, tight fits, independent references (numpy/scipy only)."""
import os
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("XLA_FLAGS","--xla_cpu_multi_thread_eigen=false")
import tempfile, warnings, numpy as np
import jax, jax.numpy as jnp, aquakin
from scipy import stats, optimize

LINEAR = """
model: {name: lin, version: "1", description: "Y1' = a + b, Y2' = b*w", references: []}
species:
  - {name: Y1, description: y1, units: mg/L, default_concentration: 0.0}
  - {name: Y2, description: y2, units: mg/L, default_concentration: 0.0}
conditions:
  - {name: T, description: T, units: K, default: 293.15}
parameters:
  a: {value: 1.0, units: "mg/L/d"}
  b: {value: 1.0, units: "mg/L/d"}
  w: {value: 1.0, units: "-"}
reactions:
  - {name: r1, description: r1, rate: "a", stoichiometry: {Y1: 1}}
  - {name: r2, description: r2, rate: "b", stoichiometry: {Y1: 1}}
  - {name: r3, description: r3, rate: "b*w", stoichiometry: {Y2: 1}}
"""
CHAIN = """
model: {name: chain, version: "1", description: "A->B->C with yield", references: []}
species:
  - {name: A, description: a, units: mg/L, default_concentration: 1.0}
  - {name: B, description: b, units: mg/L, default_concentration: 0.0}
conditions:
  - {name: T, description: T, units: K, default: 293.15}
parameters:
  k1: {value: 0.5, units: "1/d"}
  k2: {value: 0.2, units: "1/d"}
  f: {value: 0.6, units: "-"}
reactions:
  - {name: r1, description: r1, rate: "k1*[A]", stoichiometry: {A: -1}}
  - {name: r2, description: r2, rate: "f*k1*[A]", stoichiometry: {B: 1}}
  - {name: r3, description: r3, rate: "k2*[B]", stoichiometry: {B: -1}}
"""
def load(y):
    p = tempfile.mkdtemp()+"/m.yaml"; open(p,"w").write(y); return aquakin.load_model_from_file(p)
def reactor(m, rtol=1e-9, atol=1e-12, **k):
    return aquakin.BatchReactor(m, m.default_conditions(), settings=aquakin.SolverSettings(rtol=rtol, atol=atol, **k))
def chain(k1,k2,f,A0,B0,t):
    A = A0*np.exp(-k1*t); B = B0*np.exp(-k2*t)+f*k1*A0/(k2-k1)*(np.exp(-k1*t)-np.exp(-k2*t))
    return np.stack([A,B],1)
OPT = aquakin.OptimizerConfig(method="gauss_newton", tol=1e-12)
def quiet(f,*a,**k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); r=f(*a,**k)
    return r,[str(x.message)[:140] for x in w]
