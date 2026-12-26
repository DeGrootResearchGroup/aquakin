import os, sys
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("XLA_FLAGS","--xla_cpu_multi_thread_eigen=false")
os.environ.setdefault("JAX_PLATFORMS","cpu")
sys.path.insert(0,os.environ.get("AQ_ROOT","/home/user/aquakin"))  # AQ_ROOT: another checkout, e.g. v0.6.0
import tempfile, numpy as np, scipy.linalg as sl
import aquakin, jax, jax.numpy as jnp
def load(txt):
    f=tempfile.NamedTemporaryFile("w",suffix=".yaml",delete=False); f.write(txt); f.close()
    return aquakin.load_model_from_file(f.name)
CHAIN="""
model: {name: chain3, version: "1.0", description: "A->B->C and A->C", references: []}
species:
  - {name: A, units: mg/L, default_concentration: 1.0}
  - {name: B, units: mg/L, default_concentration: 0.2}
  - {name: C, units: mg/L, default_concentration: 0.1}
conditions:
  - {name: T, units: K, default: 293.15}
reactions:
  - name: r1
    rate: "k1 * exp(0.05*({T}-293.15)) * [A]"
    parameters: {k1: {value: 0.3, units: "s-1", transform: positive_log, prior: {mean: 0.35, std: 0.05}}}
    stoichiometry: {A: -1, B: +1}
  - name: r2
    rate: "k2 * [B]"
    parameters: {k2: {value: 0.12, units: "s-1", transform: none}}
    stoichiometry: {B: -1, C: +1}
  - name: r3
    rate: "s * [A]"
    parameters: {s: {value: 0.2, units: "s-1", transform: logit}}
    stoichiometry: {A: -1, C: +1}
"""
NAMES=["r1.k1","r2.k2","r3.s"]
def chain_ref(k1,k2,s,C0,T,t):
    """states (n_t,3) by matrix exponential (complex-safe), t in s"""
    a=k1*np.exp(0.05*(T-293.15))
    M=np.array([[-(a+s),0,0],[a,-k2,0],[s,k2,0]],dtype=complex)
    return np.array([sl.expm(M*tt)@np.asarray(C0,dtype=complex) for tt in t])
def tight(model,T=293.15,rtol=1e-9,**kw):
    return aquakin.BatchReactor(model,aquakin.SpatialConditions.uniform(1,T=T),settings=aquakin.SolverSettings(rtol=rtol,atol=rtol*1e-2,**kw))
