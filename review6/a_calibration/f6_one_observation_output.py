"""sigma="estimate" with fewer observations of an output than parameters only it determines: here B is measured
once and k2 moves only B. The fit passes through that point, sigma_B -> 0, the likelihood is unbounded:
AIC, the loss and the std of k2 are meaningless and nothing says so."""
from common import *
m = load(); r = aquakin.BatchReactor(m, m.default_conditions(), settings=TIGHT); g = np.random.default_rng(3)
t = np.linspace(.5, 10, 20); C0 = np.array([10., 1, 0]); c = chain(t, (.5, .3, .1), C0)
y = c[:, [0, 1]] + np.array([.1, .3])*g.normal(size=(20, 2)); y[np.arange(20) != 9, 1] = np.nan
for s in ("estimate", np.array([.1, .3])):
    for meth in ("lbfgsb", "gauss_newton"):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            f = aquakin.calibrate(r, C0, y, t, ["k1", "k2"], observed_species=["A", "B"], loss="nll", sigma=s, optimizer=OptimizerConfig(method=meth, bounds={"k1": (1e-3, 5.), "k2": (1e-3, 5.)}), transforms={"k1": "positive_log", "k2": "positive_log"}, laplace=LaplaceConfig(method="gauss_newton"))
        print(f"sigma {'estimate' if isinstance(s, str) else 'known'} {meth}: {f.params_named} +/- {f.params_named_std} (truth .3, .1), sigma {f.sigma_estimate}, dof {f.degrees_of_freedom}, AIC {aquakin.aic(f):.1f}, converged {f.converged}, intervals {f.intervals()} warnings {[str(x.message)[:200] for x in w]}")
