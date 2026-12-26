"""Finding 3 elsewhere: profile over a pool, Fisher information with a pool, integer initial_params with laplace=False."""
from base import *
print(aquakin.__version__)
m = model(); r = aquakin.BatchReactor(m, m.default_conditions()); t = np.linspace(.3, 6, 12); s = .05
y = exact(t, .6, .2, 13.4) + s*np.random.default_rng(4).normal(size=(12, 2)); G = np.array([13.3, 13.35, 13.4, 13.45, 13.5])
K = np.linspace(.58, .63, 2001); right = np.array([min(np.sum((y-exact(t, k, .2, a))**2) for k in K)/2/s**2 for a in G])
print("profile right", (right-right.min()).round(2))
J = lambda k, A: np.stack([((exact(t, k*np.exp(h), .2, A*np.exp(g))-exact(t, k*np.exp(-h), .2, A*np.exp(-g)))/2e-5/s).ravel() for h, g in ((1e-5, 0), (0, 1e-5))], 1)
j = J(.6, 13.); print("fisher right", (j.T@j).round(0).tolist())
for C0 in (np.array([13., 0, 0]), np.array([13, 0, 0])):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        for lab, go in (("profile", lambda: (lambda L: (L-L.min()).round(2))(np.asarray(aquakin.profile_likelihood(r, C0, y, t, ["k"], profile_ic="A", grid=G, observed_species=["A", "B"], loss="nll", sigma=s).loss))),
                        ("fisher", lambda: np.asarray(aquakin.fisher_information(r, [aquakin.Experiment(C0=C0, t_obs=t, observed_species=["A", "B"], sigma=s)], ["k"], free_ic=aquakin.FreeICConfig(["A"])).matrix).round(0).tolist())):
            try: print(C0.dtype, lab, go())
            except Exception as e: print(C0.dtype, lab, type(e).__name__, str(e)[:150])
    print("   ", {x.category.__name__+": "+str(x.message)[:70] for x in w})
for ip in (np.array([1., 1.]), np.array([1, 1])):
    f, w = fit(r, np.array([13.4, 0, 0]), y, t, ["k", "q"], observed_species=["A", "B"], loss="nll", sigma=s, initial_params=ip, laplace=False); print("initial_params", ip.dtype, f and (f.params_named, f.converged, f.loss), {x[:40] for x in w})
