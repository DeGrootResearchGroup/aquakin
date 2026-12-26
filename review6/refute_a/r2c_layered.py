"""Finding 2, no feed: what else the stable route drops. Data from the reactor's own solve (checked against an independent
LSODA film in r2b_film.py), true k = 0.6; layered C0 (film starts empty of A), and biofilm_reactions=[]-style restriction."""
from base import *
print(aquakin.__version__, aquakin.__file__)
m = model(); t = np.linspace(.2, 5, 10); kw = dict(n_layers=4, thickness=2e-3, area_per_volume=300., diffusivity=2e-6, boundary_layer=1e-4)
D = aquakin.DifferentiationConfig
L = np.zeros((5, 3)); L[0, 0] = 20.
for lab, ex, C0 in (("layered C0, film empty", {}, L), ("film reacts only by s", dict(biofilm_reactions=["s"]), np.array([20., 0, 0])), ("clamp_bulk", dict(clamp_bulk=True), np.array([20., 0, 0]))):
    r = aquakin.BiofilmReactor(m, m.default_conditions(), **kw, **ex)
    s = r.solve(C0, (0., 5.), t, params=np.array([.6, .2])); y = np.asarray(s.C[:, 0])
    for me in ("through_solve", "stable"):
        f, w = fit(r, C0, y[:, None], t, ["k"], observed_species=["A"], loss="nll", sigma=.2, laplace=False, initial_params=np.array([.4, .2]), diff=D(method=me))
        print(f"{lab:24s} {me:14s}", f and (f.params_named, f.converged, round(f.loss, 2)), "right 0.6", w, flush=True)
