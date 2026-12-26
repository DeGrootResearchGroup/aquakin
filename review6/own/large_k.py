"""First-order decay in untransformed k, the clock chosen so k is 0.3, 3e3, 3e6, 3e9 per second (times scale down).
Default calibrate against the exact optimum (scipy, closed form)."""
import sys; sys.path.insert(0, "../coverage")
from models import *
import numpy as np, warnings
from scipy.optimize import minimize_scalar
from aquakin import *
warnings.simplefilter("ignore")
rng = np.random.default_rng(0); x = np.linspace(1, 8, 8); y = 10*np.exp(-.3*x)+.3*rng.standard_normal(8)
u = minimize_scalar(lambda k: ((10*np.exp(-k*x)-y)**2).sum(), bounds=(.05, 1), method="bounded", options=dict(xatol=1e-12)).x
for s in (1, 1e4, 1e7, 1e10):
    m = load(DECAY.replace("value: 0.3", f"value: {.5*s}")); r = BatchReactor(m, m.default_conditions())
    f = calibrate(r, [10., 0], y, x/s, ["r1.k"], observed_species=["A"], loss="nll", sigma=.3, laplace=False)
    print(f"size {s:.0e}: start 0.5, got {f.params_named['r1.k']/s:.5f}, right {u:.5f}, converged {f.converged}, n_iter {f.n_iter}", flush=True)
