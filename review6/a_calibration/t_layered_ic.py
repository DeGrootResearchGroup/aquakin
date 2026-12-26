"""free_ic with a layered (n_layers+1, n_species) biofilm C0, 1 or 2 pools."""
from common import *
import jax.numpy as jnp
m = load()
r = aquakin.BiofilmReactor(m, m.default_conditions(), n_layers=2, thickness=5e-4, area_per_volume=200., diffusivity=1e-4, boundary_layer=1e-4)
t = np.linspace(.5, 10, 8); C2 = jnp.array([[8., 1, 0], [0., 0, 0], [0, 0, 0]])
y = np.asarray(r.solve(C2, (0., 10.), t).C[:, :2])
for sp in (["A"], ["A", "B"], ["B", "A", "D"]):
    try:
        f = aquakin.calibrate(r, C2.at[0, 0].set(5.), y, t, ["k1"], observed_species=["A", "B"], loss="nll", sigma=.05, laplace=False, free_ic=FreeICConfig(sp))
        print(sp, f.params_named, f.ic_named, f.C0_fitted)
    except Exception as e: print(sp, type(e).__name__, str(e)[:200])
