"""Same 14 observations as one dataset or as two (12 + 2): mse/wmse sum each dataset's MEAN, so a point of the short
dataset weighs 6 times one of the long; nll does not. Reference: pooled least squares by scipy on the closed form."""
from common import *
from scipy.optimize import minimize_scalar
m = load(); r = aquakin.BatchReactor(m, m.default_conditions(), settings=TIGHT); g = np.random.default_rng(1)
t = np.sort(g.uniform(.5, 10, 14)); C0 = np.array([10., 1, 0]); f = lambda k, t: chain(t, (.5, k, .1), C0)[:, 0]
y = f(.3, t) + .5*g.normal(size=14); a = np.array([i in (3, 9) for i in range(14)])
right = minimize_scalar(lambda k: np.sum((f(k, t)-y)**2), bounds=(.1, .6), method="bounded", options=dict(xatol=1e-12)).x
for loss, s in (("mse", None), ("wmse", .5), ("nll", .5), ("nll", "estimate")):
    k = [aquakin.calibrate(r, C, o, tt, ["k1"], observed_species=["A"], loss=loss, sigma=s, laplace=False).params_named["k1"]
         for C, o, tt in ((C0, y, t), ([C0, C0], [y[~a], y[a]], [t[~a], t[a]]))]
    print(f"{loss} {s}: one dataset {k[0]:.5f}, split in two {k[1]:.5f}, pooled least squares {right:.5f}")
