"""Finding 3. Pools: true A0 = 13.4, guess 9; k = 0.6. Reference: my linear least squares for A0 at the best k (scan)."""
from base import *
print(aquakin.__version__)
m = model(); r = aquakin.BatchReactor(m, m.default_conditions()); t = np.linspace(.3, 6, 12)
y = exact(t, .6, .2, 13.4) + .05*np.random.default_rng(4).normal(size=(12, 2))
best = min((np.sum((y-(a:=np.sum(y*(g:=exact(t, k, .2, 1.)))/np.sum(g*g))*g)**2), k, a) for k in np.linspace(.55, .65, 4001))
print("right k, A0", best[1:])
F = aquakin.FreeICConfig(["A"])
for lab, C0 in (("float", np.array([9., 0, 0])), ("np int", np.array([9, 0, 0])), ("list of ints", [9, 0, 0]), ("jnp int", __import__("jax").numpy.array([9, 0, 0])), ("model.concentrations({'A': 9})", m.concentrations({"A": 9}))):
    for me in ("lbfgsb", "gauss_newton"):
        f, w = fit(r, C0, y, t, ["k"], observed_species=["A", "B"], loss="nll", sigma=.05, free_ic=F, optimizer=aquakin.OptimizerConfig(method=me))
        print(f"{lab:32s} {me:12s}", f and (f.params_named, f.ic_named, "C0_fitted", f.C0_fitted, "conv", f.converged, "loss", round(f.loss, 1), "std", f.params_named_std), w)
for ip in (np.array([1., 1.]), np.array([1, 1]), [1, 1]):
    f, w = fit(r, np.array([13.4, 0, 0]), y, t, ["k", "q"], observed_species=["A", "B"], loss="nll", sigma=.05, initial_params=ip)
    print("initial_params", repr(ip), f and (f.params_named, f.converged), w)
# plain solve with an integer C0
print("solve int C0 err", abs(np.asarray(r.solve(np.array([9, 0, 0]), (0., 6.), t).C[:, 0])-9*np.exp(-.6*t)).max())
