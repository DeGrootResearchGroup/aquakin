"""A fit of k and the starting pool, then predictive_band from the fitted start: does the
band hold the pool's uncertainty? Prints the band's half width beside the exact one (closed form)."""
from models import *
import numpy as np, warnings
from aquakin import *
t = np.linspace(1, 8, 8); s = .7
rng = np.random.default_rng(3); y = 10*np.exp(-.3*t)+s*rng.standard_normal(8)
m = load(DECAY); r = BatchReactor(m, m.default_conditions())
fit = calibrate(r, [10., 0.], y, t, ["r1.k"], transforms={"r1.k": "positive_log"}, observed_species=["A"], loss="nll", sigma=s,
                free_ic=FreeICConfig(species=["A"]), laplace=LaplaceConfig(include_ic=True, method="gauss_newton"))
te = np.array([1e-6, 1., 2., 4., 8.])
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    b = fit.predictive_band(r, fit.C0_fitted[0], te, n_draw=400, observed_species=["A"])
print("warnings:", [str(x.message)[:200] for x in w])
k, A = fit.params_named["r1.k"], fit.ic_named[0]["A"]
C = np.asarray(fit.joint_cov); J = A*np.exp(-k*te)[:, None]*np.stack([-k*te, np.ones(5)], 1)
print("fitted", k, A, "joint std", np.sqrt(np.diag(C)), "corr", C[0, 1]/np.sqrt(C[0, 0]*C[1, 1]))
print("t                 ", te)
print("got   half width  ", np.round((b.hi-b.lo)[:, 0]/2, 3))
print("right half width  ", np.round(1.96*np.sqrt(np.einsum('ti,ij,tj->t', J, C, J)), 3), "(delta method, both)")
