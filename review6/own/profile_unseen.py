"""Profile of k1 from A alone (5 points, noise estimated) with k2, which A never sees, left free as well or not.
The interval must be the same: k2 changes nothing in the data. Own reference: closed form, exact t threshold."""
import sys; sys.path.insert(0, "../coverage")
from models import *
import numpy as np, warnings
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import t as T
from aquakin import *
warnings.simplefilter("ignore")
t = np.linspace(1, 5, 5); y = 10*np.exp(-.6*t)+.5*np.random.default_rng(4).standard_normal(5)
sse = lambda k: ((10*np.exp(-k*t)-y)**2).sum()
k = minimize_scalar(sse, bounds=(.1, 3), method="bounded", options=dict(xatol=1e-12)).x
thr = 2.5*np.log1p(T.ppf(.975, 4)**2/4); g = lambda x: 2.5*np.log(sse(x)/sse(k))-thr
print("right", round(thr, 3), round(brentq(g, .05, k), 4), round(brentq(g, k, 5), 4))
m = load(CHAIN); r = BatchReactor(m, m.default_conditions())
for free in (["r1.k1", "r2.k2"],):
    p = profile_likelihood(r, np.array([10., 0, 0]), y, t, free, profile_param="r1.k1", grid=np.linspace(.6*k, 1.7*k, 12), observed_species=["A"],
        transforms={n: "positive_log" for n in free}, loss="nll", sigma="estimate", optimizer=OptimizerConfig())
    print("free", free, "delta", getattr(p, "delta", 1.92), "ci", p.ci, flush=True)
