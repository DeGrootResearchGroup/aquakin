"""The E criterion raises from 8 of the 60 starts of a_abc2 on both trees: what SLSQP asked for."""
import tempfile, numpy as np, jax.numpy as jnp, aquakin, aquakin.integrate.experiment_design as ed
from problems import *
p = P["a_abc2"]; f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False); f.write(yaml(p, 1., "d")); f.close()
m = aquakin.load_model_from_file(f.name); R = aquakin.BatchReactor(m, m.default_conditions()); mi = ed.minimize
def spy(fun, x0, **k):
    def g(x): print("  x", x, end=" "); r = fun(x); print("->", r[0], r[1]); return r
    return mi(g, x0, **k)
ed.minimize = spy
try: aquakin.optimize_experiment(R, aquakin.Experiment(jnp.array([1., 0.]), np.array([34.55647910976552, 47.37455621457422]), .02, observed_species=["B"]), p["names"], criterion="E", time_bounds=p["win"], min_spacing=.5)
except Exception as e: print([l for l in str(e).splitlines() if "Error" in l or "rror:" in l][:6])
