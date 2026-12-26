"""laplace=False, sigma="estimate", output B observed once: sigma_B -> 0 and AIC / compare_models use it, no warning."""
from common import *
m = load(); r = aquakin.BatchReactor(m, m.default_conditions(), settings=TIGHT); g = np.random.default_rng(3)
t = np.linspace(.5, 10, 20); C0 = np.array([10., 1, 0]); c = chain(t, (.5, .3, .1), C0)
y = c[:, [0, 1]] + np.array([.1, .3])*g.normal(size=(20, 2)); y[np.arange(20) != 9, 1] = np.nan
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); F = {}
    for n, fr in (("k1 only (true model: k2 = .1 fixed)", ["k1"]), ("k1, k2", ["k1", "k2"])):
        F[n] = aquakin.calibrate(r, C0, y, t, fr, observed_species=["A", "B"], loss="nll", sigma="estimate", laplace=False,
             transforms={x: "positive_log" for x in fr}, optimizer=OptimizerConfig(method="gauss_newton"))
    q = aquakin.compare_models(F)
print("AIC", q.values, "weights", q.weights, "sigma", {n: f.sigma_estimate for n, f in F.items()}, "warnings", [str(x.message)[:90] for x in w])
