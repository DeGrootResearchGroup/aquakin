import os
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("XLA_FLAGS","--xla_cpu_multi_thread_eigen=false")
import warnings
import aquakin, jax, jax.numpy as jnp, numpy as np
from aquakin import *
FX="/home/user/aquakin/tests/fixtures/"
def fx(n): return aquakin.load_model_from_file(FX+n+".yaml")
def tryit(f):
    try: return f()
    except Exception as e: return f"{type(e).__name__}: {str(e)[:140]}"
