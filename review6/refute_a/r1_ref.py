"""Finding 1, own check. Reference: a fine 1-D grid + parabola in log k on chi2/2 computed from reactor.solve only;
std from the same curvature. Prints where calibrate stops in standard deviations, by start distance.
usage: r1_ref.py model param species true_mult tr loss method"""
import sys, warnings, numpy as np, aquakin
from aquakin import OptimizerConfig
mod, N, sp, tend = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
loss = sys.argv[5]; meth = sys.argv[6]; tr = sys.argv[7]; tol = float(sys.argv[8]) if len(sys.argv) > 8 else 1e-6
m = aquakin.load_model(mod); r = aquakin.BatchReactor(m, m.default_conditions())
i = m.param_index[N]; p = np.asarray(m.default_parameters()); C0 = m.default_concentrations(); kt = p[i]
t = np.linspace(tend/12, tend, 12); j = m.species_index[sp]
def S(k):
    q = p.copy(); q[i] = k
    return np.asarray(r.solve(C0, t_span=(0., tend), t_eval=t, params=q).C)[:, j]
c = S(kt); sig = .03*abs(c).max(); y = c + sig*np.random.default_rng(1).normal(size=12)
f = lambda k: float(np.sum(((S(k)-y)/sig)**2)/2)
# Gauss-Newton in log k with a central-difference Jacobian, my own
u = np.log(kt)
for _ in range(12):
    J = (S(np.exp(u+1e-3))-S(np.exp(u-1e-3)))/2e-3/sig; e = (S(np.exp(u))-y)/sig
    u -= (J@e)/(J@J)
k_r = np.exp(u); sd = k_r/np.sqrt(J@J)
print(f"{mod} {N} from {sp}: reference {k_r:.5g} +/- {sd:.3g} ({sd/k_r:.1%}), chi2/2 {f(k_r):.2f}; {loss} {meth} {tr} tol {tol:g}; sd*tol = {sd*1e-6:.3g}")
lb = m.parameter_bounds[N] if hasattr(m, "parameter_bounds") else None
for mult in (.3, .7, .9, 1.1, 1.5, 3.):
    q = p.copy(); q[i] = k_r*mult
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        kw = dict(observed_species=[sp], loss=loss, sigma={"mse": None, "nll": sig, "wmse": sig, "est": "estimate"}[loss], initial_params=q,
                  transforms={N: tr}, optimizer=OptimizerConfig(method=meth, tol=tol))
        kw["loss"] = "nll" if loss == "est" else loss
        note = ""
        try: a = aquakin.calibrate(r, C0, y, t, [N], **kw)
        except ValueError as ex:
            note = "default call RAISED: " + str(ex)[:50]; a = aquakin.calibrate(r, C0, y, t, [N], laplace=False, **kw)
    g = a.params_named[N]; s = (a.params_named_std or {}).get(N, float("nan"))
    print(f"  start {mult:3.1f}x: got {g/k_r:7.4f}x = {(g-k_r)/sd:+8.2f} sd  reported std {s:.2g} conv {a.converged} nit {a.n_iter} chi2/2 {f(g):.1f} {[x.category.__name__ for x in w]} {note}", flush=True)
