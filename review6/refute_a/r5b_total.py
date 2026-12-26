"""Finding 5 in a plausible fit: B measured once at t = 0+ , its initial pool fitted too (free_ic), noise estimated, laplace=False."""
from base import *
print(aquakin.__version__)
m = model(); r = aquakin.BatchReactor(m, m.default_conditions()); t = np.linspace(.3, 6, 16); g = np.random.default_rng(5)
y = exact(t, .6, .2, 20., 3.) + np.array([.2, .4])*g.normal(size=(16, 2)); y[1:, 1] = np.nan
for lap in (False, True):
    F = {}; W = {}
    for lab, kw in (("true structure", {}), ("B0 fitted", dict(free_ic=aquakin.FreeICConfig(["B"])))):
        F[lab], W[lab] = fit(r, np.array([20., 3., 0]), y, t, ["k"], observed_species=["A", "B"], loss="nll", sigma="estimate", laplace=lap, optimizer=aquakin.OptimizerConfig(method="gauss_newton"), **kw)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); c = aquakin.compare_models(F, "aicc")
    print("laplace", lap, {k: (v.sigma_estimate, v.converged) for k, v in F.items()}, "best:", c.best, c.delta, c.weights, "fit warnings", W, "compare warnings", len(w))
for q in (1e-9, 1e-8): pass
