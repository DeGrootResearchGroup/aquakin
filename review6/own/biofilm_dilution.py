"""Edit BiofilmReactor.dilution_rate before the first solve: ignored now, honoured in 0.6.0.
Reference: a reactor built with the value."""
import sys; sys.path.insert(0, "/home/user/aquakin/review6/coverage")
from models import *
import numpy as np, jax.numpy as jnp, warnings, inspect
warnings.simplefilter("ignore")
print(aquakin.__file__, aquakin.__version__)
m = load(DECAY)
def mk(d):
    return aquakin.BiofilmReactor(m, m.default_conditions(), n_layers=3, thickness=1e-4, area_per_volume=10., diffusivity=1e-4, dilution_rate=d, boundary_layer=1e-4, feed=jnp.array([10., 0.])) 
try: r = mk(1.)
except TypeError as e: print(e, inspect.signature(aquakin.BiofilmReactor.__init__)); raise SystemExit
q = lambda r: float(np.asarray(r.solve(jnp.array([0., 0.]), (0., 5.), jnp.array([5.])).C)[-1].ravel()[0])
r.dilution_rate = 4.
print("edited to 4 before the first solve:", q(r), "| built with 4:", q(mk(4.)), "| built with 1:", q(mk(1.)))
