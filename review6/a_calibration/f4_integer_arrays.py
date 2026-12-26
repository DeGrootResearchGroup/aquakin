"""Integer-typed C0 with free_ic, or integer initial_params: JAX writes the fitted floats into an integer array."""
from common import *
m = load(); r = aquakin.BatchReactor(m, m.default_conditions())
t = np.linspace(.5, 10, 12); y = chain(t, (.5, .3, .1), (7.6, 1, 0))[:, :2] + .02*np.random.default_rng(0).normal(size=(12, 2))
def go(lab, right, get, **kw):
    a = dict(C0=np.array([5., 1., 0.]), initial_params=None, free_ic=None); a.update(kw); C0 = a.pop("C0")
    for meth in ("lbfgsb", "gauss_newton"):
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                f = aquakin.calibrate(r, C0, y, t, ["k1"], observed_species=["A", "B"], loss="nll", sigma=.02, laplace=False, optimizer=OptimizerConfig(method=meth), **a)
            print(f"{lab:32s} {meth:12s} got {get(f)} right {right} loss {f.loss:.4g} converged {f.converged} C0_fitted {f.C0_fitted} warnings {sorted({x.category.__name__+': '+str(x.message)[:80] for x in w})}")
        except Exception as e: print(lab, meth, type(e).__name__, str(e)[:250])
ic = FreeICConfig(["A"]); G = lambda f: (round(f.params_named["k1"], 4), f.ic_named and round(f.ic_named[0]["A"], 4))
go("float C0, free_ic", (.3, 7.6), G, free_ic=ic)
go("int C0, free_ic", (.3, 7.6), G, C0=np.array([5, 1, 0]), free_ic=ic)
y = chain(t, (1., .3, 1.), (5, 1, 0))[:, :2] + .02*np.random.default_rng(0).normal(size=(12, 2))
go("float initial_params", .3, G, initial_params=np.array([1., 1., 1.]))
go("int initial_params", .3, G, initial_params=np.array([1, 1, 1]))
