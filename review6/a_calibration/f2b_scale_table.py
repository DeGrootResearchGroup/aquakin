"""Untransformed parameters of very different size: does calibrate leave the start and say converged?
Model: B = a t, zero order in both, with the rate scaled:  rate = k * S  where S is a fixed scale."""
from common import *
from scipy.optimize import minimize_scalar
Y = """
model: {name: sc, version: "1.0", description: "decay with k = K/UNIT", references: []}
species:
  - {name: A, description: a, units: g/m3, default_concentration: 10.0}
  - {name: B, description: b, units: g/m3, default_concentration: 0.0}
conditions:
  - {name: T, description: temp, units: K, default: 293.15}
parameters:
  k: {value: %r, units: "1/d"}
reactions:
  - {name: r, description: one, rate: "k * %r * [A]", stoichiometry: {A: -1, B: 1}}
"""
import sys
t = np.linspace(.5, 10, 12); C0 = np.array([10., 0.])
y = 10*np.exp(-.3*t) + .2*np.random.default_rng(0).normal(size=12)
right = minimize_scalar(lambda k: np.sum((10*np.exp(-k*t)-y)**2), bounds=(.1, .6), method="bounded", options=dict(xatol=1e-12)).x
for size in [float(a) for a in sys.argv[1:]] or (1e-9, 1e-3, 1., 1e2, 1e3, 1e4, 1e5, 1e7, 1e9):
    m = load(Y % (.2*size, 1/size)); r = aquakin.BatchReactor(m, m.default_conditions(), settings=TIGHT)
    for loss, sig in (("mse", None), ("nll", .2), ("nll", "estimate"), ("wmse", .2)):
        for meth in ("lbfgsb", "gauss_newton"):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                f = aquakin.calibrate(r, C0, y, t, ["k"], observed_species=["A"], loss=loss, sigma=sig, laplace=False, optimizer=OptimizerConfig(method=meth))
            g = f.params_named["k"]/size
            print(f"size {size:g} {loss},{sig} {meth}: got k/size {g:.5f} right {right:.5f} (start .2) converged={f.converged} nit={f.n_iter} warn={len(w)} {'<<<' if abs(g/right-1)>1e-3 else ''} {f.message[:50]}", flush=True)
