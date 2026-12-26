"""A large untransformed parameter (the default transform): SciPy's absolute gradient tests (pgtol 1e-6,
least_squares gtol 1e-8) are met at the start, since d loss / dk ~ 1/k. The shipped uv_h2o2 model,
target decay, true k_OH_target = 2e9, start at the model default 5e9, 3 % noise. Right: least squares
by scipy on log k through reactor.solve alone."""
from common import *
import jax.numpy as jnp
from scipy.optimize import least_squares
m = aquakin.load_model("uv_h2o2"); r = aquakin.BatchReactor(m, m.default_conditions())
N = "OH_target.k_OH_target"; i = m.param_index[N]; p = m.default_parameters(); C0 = m.default_concentrations()
half = None
t = np.linspace(20., 600., 10); j = m.species_index["target"]
S = lambda k: np.asarray(r.solve(C0, t_span=(0., t[-1]), t_eval=t, params=p.at[i].set(k)).C)[:, j]
clean = S(2e9); sig = .03*clean.max(); y = clean + sig*np.random.default_rng(0).normal(size=10)
ls = least_squares(lambda u: (S(np.exp(u[0]))-y)/sig, [np.log(5e9)], diff_step=1e-4)
right = float(np.exp(ls.x[0])); nll = lambda k: np.sum(((S(k)-y)/sig)**2)/2
print(f"target/C0 from {clean[0]/C0[j]:.2f} to {clean[-1]/C0[j]:.2f}; RIGHT k = {right:.4g}; chi2/2 {nll(right):.2f} against {nll(5e9):.1f} at the start")
for loss, s in (("mse", None), ("nll", sig), ("nll", "estimate"), ("wmse", sig)):
    for meth in ("lbfgsb", "gauss_newton"):
        for tr in ("none", "positive_log"):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                fit = lambda lap: aquakin.calibrate(r, C0, y, t, [N], observed_species=["target"], loss=loss, sigma=s, transforms={N: tr}, optimizer=OptimizerConfig(method=meth), laplace=lap)
                try: f = fit(True)
                except ValueError as e: print("   laplace=True raised:", str(e)[:60]); f = fit(False)
            g = f.params_named[N]
            print(f"{loss:4s} {'est' if s=='estimate' else '':3s} {meth:12s} {tr:12s} got {g:.4g} +/- {(f.params_named_std or {N: float("nan")})[N]:.2g} right {right:.4g}  n_iter {f.n_iter} converged {f.converged} warnings {len(w)} {'<<< WRONG' if abs(g/right-1)>.01 else ''} {f.message[:48]}", flush=True)
print("--- default laplace=True, start 2.5e9 (loss still convex there): silent, with a standard deviation")
f = aquakin.calibrate(r, C0, y, t, [N], observed_species=["target"], loss="nll", sigma=sig, initial_params=p.at[i].set(2.5e9))
print(f"got {f.params_named[N]:.4g} +/- {f.params_named_std[N]:.2g} right {right:.4g} (chi2/2 {nll(f.params_named[N]):.1f} against {nll(right):.1f}), n_iter {f.n_iter}, converged {f.converged}")
