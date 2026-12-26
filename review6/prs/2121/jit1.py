"""First use of a model inside jax.jit, in a fresh process; then outside. RIGHT: the same solve in a process that never traced."""
import sys,warnings; warnings.simplefilter("ignore")
import aquakin,jax,jax.numpy as jnp,numpy as np
from aquakin import *
n=sys.argv[1]
def f(s,m=None):
    m=load_model(n); C=m.default_concentrations(); return BatchReactor(m,m.default_conditions()).solve(C*s,(0.,1.),params=m.default_parameters()).C[-1]
if sys.argv[2]=="jit":
    try: a=np.asarray(jax.jit(f)(1.)); print(n,"inside",np.linalg.norm(a))
    except Exception as e: print(n,"inside",type(e).__name__)
try: print(n,sys.argv[2],"outside",np.linalg.norm(np.asarray(f(1.))))
except Exception as e: print(n,"outside",type(e).__name__)
