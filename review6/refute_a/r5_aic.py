"""Finding 5. B sampled once, q reaches only B: sigma_B -> 0. Reference: the least-squares AIC on the closed form is -infinity."""
from base import *
print(aquakin.__version__)
m = model(); r = aquakin.BatchReactor(m, m.default_conditions()); t = np.linspace(.3, 6, 16); g = np.random.default_rng(5)
full = exact(t, .6, .2, 20.) + np.array([.2, .4])*g.normal(size=(16, 2))
import sys
for nB in [int(x) for x in sys.argv[1:]] or (1, 2, 3):
    y = full.copy(); keep = np.linspace(4, 12, nB).astype(int); y[~np.isin(np.arange(16), keep), 1] = np.nan
    for lap in (True, False):
        for meth in ("lbfgsb", "gauss_newton"):
            F = {}
            for free in (["k"], ["k", "q"]):
                F["+".join(free)], w = fit(r, m.default_concentrations(), y, t, free, observed_species=["A", "B"], loss="nll", sigma="estimate", laplace=lap, optimizer=aquakin.OptimizerConfig(method=meth))
            f = F["k+q"]
            with warnings.catch_warnings(record=True) as w2:
                warnings.simplefilter("always")
                try: c = aquakin.compare_models(F).delta
                except Exception as e: c = repr(e)[:100]
                try: cc = aquakin.compare_models(F, "aicc").delta
                except Exception as e: cc = repr(e)[:100]
            print(f"B x{nB} laplace {lap!s:5s} {meth:12s} sigma {f and f.sigma_estimate} conv {f and f.converged} aic delta {c} aicc {cc} | fit warns {w} | compare warns {len(w2)}")
