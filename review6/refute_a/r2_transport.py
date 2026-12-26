"""Finding 2. A fed, diluted bulk without wall uptake (dA/dt = D (Ain - A) - k A); closed form; true k = 0.6."""
from base import *
print(aquakin.__version__)
D = aquakin.DifferentiationConfig; m = model(); t = np.linspace(.5, 8, 10); C0 = np.array([4., 0, 0])
r = aquakin.BiofilmReactor(m, m.default_conditions(), n_layers=3, thickness=3e-4, area_per_volume=1e-8, diffusivity=1e-4,
                           boundary_layer=1e-4, feed=np.array([20., 0, 0]), dilution_rate=.8)
ss = .8*20/(.8+.6); y = ss + (4-ss)*np.exp(-1.4*t)
for d in (None, D(method="through_solve"), D(method="stable"), D()):
    f, w = fit(r, C0, y[:, None], t, ["k"], observed_species=["A"], loss="mse", initial_params=np.array([.4, .2]), **({} if d is None else {"diff": d}))
    print("biofilm", None if d is None else d.method, "k", f and f.params_named, "right 0.6", f and (f.converged, f.loss, f.at_bound), w)
# held bulk (no feed): the documented default use of the reactor, biofilm active
r2 = aquakin.BiofilmReactor(m, m.default_conditions(), n_layers=6, thickness=5e-4, area_per_volume=300., diffusivity=1e-4, boundary_layer=1e-4)
y2 = np.asarray(r2.solve(C0, (0., 8.), t).C[:, 0])
for me in ("through_solve", "stable"):
    f, w = fit(r2, C0, y2[:, None], t, ["k"], observed_species=["A"], initial_params=np.array([.4, .2]), diff=D(method=me))
    print("biofilm no feed", me, f and f.params_named, "right 0.6", f and f.loss, w)
x = aquakin.PlugFlowReactor(m, m.default_conditions(), n_points=11, length=10., velocity=1.)
for me in ("through_solve", "stable"):
    f, w = fit(x, C0, (4*np.exp(-.6*t))[:, None], t, ["k"], observed_species=["A"], diff=D(method=me))
    print("pfr", me, f and f.params_named, w)
