"""Finding 4. One species, two instruments."""
from base import *
print(aquakin.__version__)
m = model(); r = aquakin.BatchReactor(m, m.default_conditions()); t = np.linspace(.3, 6, 25); g = np.random.default_rng(2)
a = exact(t, .6, .2, 20.)[:, 0]; y = np.stack([a+.2*g.normal(size=25), a+1.5*g.normal(size=25)], 1)
def tryload(lab, f):
    p = tempfile.mkdtemp()+"/fit"
    try:
        f.save(p); q = aquakin.load_calibration(p)
        print(lab, "in memory", f.sigma_estimate, "loaded", q.sigma_estimate, "aic same", aquakin.aic(f) == aquakin.aic(q))
        try: print("    band width same:", np.allclose(*[np.asarray(z.predictive_band(r, m.default_concentrations(), t, n_draw=20).lo) for z in (f, q)]))
        except Exception as e: print("    band", type(e).__name__, str(e)[:120])
    except Exception as e: print(lab, "save/load raised", type(e).__name__, str(e)[:220])
for lap in (True, False):
    f, w = fit(r, m.default_concentrations(), y, t, ["k"], observed_species=["A", "A"], loss="nll", sigma="estimate", laplace=lap)
    print("fit", f.params_named, f.sigma_estimate, w); tryload(f"A, A laplace={lap}", f)
f, w = fit(r, m.default_concentrations(), y, t, ["k"], observation_fn=lambda C, p: __import__("jax").numpy.stack([C[0], C[0]]), loss="nll", sigma="estimate"); tryload("observation_fn", f)
f, w = fit(r, m.default_concentrations(), y, t, ["k"], observed_species=["A", "A"], loss="nll", sigma=np.array([.2, 1.5])); tryload("given sigma", f)
