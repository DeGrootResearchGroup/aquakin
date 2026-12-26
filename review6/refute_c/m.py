import os
os.environ["OMP_NUM_THREADS"]="1"; os.environ["XLA_FLAGS"]="--xla_cpu_multi_thread_eigen=false"
import tempfile, warnings, time
import numpy as np, jax, jax.numpy as jnp, aquakin as aq
def mk(k=0.2, unit="1/s", cond=False):
    """P -> W, first order, rate k [P] (times a lamp field w)."""
    t=f'''model:
  name: pq
  version: "1.0"
  description: "one decay"
  references: []
species:
  - {{name: P, description: p, units: mol/L, default_concentration: 1.0}}
  - {{name: W, description: q, units: mol/L, default_concentration: 0.0}}
conditions:
{'  - {name: w, description: lamp, units: "-", default: 1.0}' if cond else '  []'}
reactions:
  - name: r
    description: d
    rate: "k * [P]{' * {w}' if cond else ''}"
    parameters: {{k: {{value: {k}, units: "{unit}"}}}}
    stoichiometry: {{P: -1, W: 1}}
'''
    f=tempfile.NamedTemporaryFile("w",suffix=".yaml",delete=False); f.write(t); f.close()
    return aq.load_model_from_file(f.name)
def T(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: r=f()
        except Exception as e: r=f"{type(e).__name__}: {str(e)[:170]}"
    if w: print("   [warning]",str(w[0].message)[:170])
    return r
Y=jnp.array([1.,0.])
