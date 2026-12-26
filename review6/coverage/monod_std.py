"""Monod growth, S and X measured, noise estimated: calibrate's default standard deviations (fd)
against the reference Hessian, per replicate and at several tolerances."""
import sys
from models import *
import models, numpy as np, warnings
from aquakin import *
from cases import *
warnings.simplefilter("ignore")
name = "Monod n=10x2, sigma estimated"; c = CASES[name]; idx = list(CASES).index(name)
truth, y = simulate(c, 5000, 1000+idx); y = y[:4]; f = ref_fit(c, truth[:4], y)
sd, nu = f.laplace("fd"); sg, _ = f.laplace("gauss_newton"); raw, _ = f.laplace("fd", correct=False)
print("ref H step check", [np.round(np.linalg.inv(f.hess(f.theta, h))[:, 0, 0]**.5, 4) for h in (3e-4, 1e-3, 3e-3)])
m = load(MONOD)
for i in range(4):
    print("rep", i, "reference fd", sd[i].round(4), "gn", sg[i].round(4), "uncorrected fd", raw[i].round(4))
    for meth, rtol in (("fd", None), ("fd", 1e-10), ("gauss_newton", None)):
        r = BatchReactor(m, m.default_conditions(), **({} if rtol is None else dict(settings=SolverSettings(rtol=rtol))))
        fit = calibrate(r, c["C0"][0], y[i], c["t"][0], c["names"], transforms={n: "positive_log" for n in c["names"]}, observed_species=c["obs"], loss="nll", sigma="estimate", laplace=LaplaceConfig(method=meth))
        print("   aquakin", meth, rtol, np.asarray(fit.posterior_std_unconstrained).round(4), "d theta", (np.log(list(fit.params_named.values()))-f.theta[i]))
    if len(sys.argv) < 2 and i == 1: break
