"""The same integer C0 in profile_likelihood(profile_ic=) and fisher_information(free_ic=)."""
from common import *
import inspect
m = load(); r = aquakin.BatchReactor(m, m.default_conditions())
t = np.linspace(.5, 10, 12); y = chain(t, (.5, .3, .1), (7.6, 1, 0))[:, :2] + .02*np.random.default_rng(0).normal(size=(12, 2))
nll = lambda A0: np.min([np.sum(((chain(t, (.5, k, .1), (A0, 1, 0))[:, :2]-y)/.02)**2)/2 for k in np.linspace(.29, .32, 601)])
grid = np.array([7.5, 7.55, 7.6, 7.65, 7.7]); right = np.array([nll(a) for a in grid]); right -= right.min()
for C0 in (np.array([7., 1, 0]), np.array([7, 1, 0])):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            q = aquakin.profile_likelihood(r, C0, y, t, ["k1"], profile_ic="A", grid=grid, observed_species=["A", "B"], loss="nll", sigma=.02, optimizer=OptimizerConfig())
            l = np.asarray(q.loss); print("profile", C0.dtype, "got", np.round(l-l.min(), 2), "right", np.round(right, 2))
        except Exception as e: print("profile", C0.dtype, type(e).__name__, str(e)[:200])
        try:
            F = aquakin.fisher_information(r, [aquakin.Experiment(C0=C0, t_obs=t, observed_species=["A", "B"], sigma=.02)], ["k1"], free_ic=FreeICConfig(["A"]))
            print("fisher", C0.dtype, "\n", np.asarray(F.matrix))
        except Exception as e: print("fisher", C0.dtype, type(e).__name__, str(e)[:200])
    print("   warnings", {str(x.message)[:70] for x in w})
