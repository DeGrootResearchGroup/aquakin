"""optimize_design, new against old, on random convex 2-D problems with one limit: excess over the best of a dense
grid, and the feasible flag. Then hand-picked edges: tiny slope at the start, equal bounds, multistart, limit << function."""
import sys, os; sys.path.insert(0, os.environ["AQ_ROOT"])
import numpy as np, jax.numpy as jnp, aquakin, warnings; warnings.simplefilter("ignore")
from aquakin import optimize_design as od, Constraint as C
print(aquakin.__file__)
rng = np.random.default_rng(0); bad = []; worst = 0; nfail = 0
for j in range(25):
    c = rng.uniform(-1, 4, 2); w = 10**rng.uniform(-1, 1, 2); lim = rng.uniform(.5, 5); fs = 10**rng.uniform(-9, 6); cs = 10**rng.uniform(-9, 6); off = rng.choice([0, 1e3])
    f = lambda x: fs*(w[0]*(x[0]-c[0])**2+w[1]*(x[1]-c[1])**2+off); g = lambda x: cs*(x[0]+2*x[1])
    r = od(f, [(0, 3), (0, 3)], constraints=[C(fn=g, upper=cs*lim)])
    G = np.stack(np.meshgrid(np.linspace(0, 3, 601), np.linspace(0, 3, 601)), -1).reshape(-1, 2); ok = G[:, 0]+2*G[:, 1] <= lim+1e-12
    v = w[0]*(G[:, 0]-c[0])**2+w[1]*(G[:, 1]-c[1])**2; best = v[ok].min(); got = w[0]*(r.x[0]-c[0])**2+w[1]*(r.x[1]-c[1])**2
    ex = (got-best)/(np.ptp(v)); over = (r.x[0]+2*r.x[1])/lim-1; nfail += not r.success
    if ex > 1e-3 or over > 1.1e-4 or not r.feasible: bad.append((j, f"fs {fs:.0e} cs {cs:.0e} off {off}", round(ex, 5), round(over, 6), r.feasible, r.success))
print("random: bad", len(bad), "of 25; not converged", nfail); [print("  ", b) for b in bad[:6]]
def show(lab, r, right): print(f"{lab}: x {np.round(r.x, 5)} right {right} feasible {r.feasible} success {r.success}")
for e in (1e-3, 1e-6, 1e-9): show(f"start {e:g} from the minimum", od(lambda x: (x[0]-1)**2+3, [(0, 2)], x0=[1+e]), 1)
show("start 1e-9 from a maximum", od(lambda x: jnp.cos(x[0]), [(-3., 4.)], x0=[1e-9]), "3.14159 or -3")
show("equal bounds", od(lambda x: (x[0]-1)**2+(x[1]-1)**2, [(0, 3), (2, 2)]), "[1 2]")
show("multistart", od(lambda x: jnp.sin(3*x[0])+.1*x[0], [(0, 6)], n_starts=8), 1.5597)
show("limit 1e-6 of the function", od(lambda x: -x[0], [(0, 1)], constraints=[C(fn=lambda x: 1e6*x[0]**2, upper=1.)]), .001)
show("maximize, tiny", od(lambda x: 1e-9*x[0]*(2-x[0]), [(0, 5)], maximize=True), 1)
show("pH-like window", od(lambda x: x[0], [(0, 14)], constraints=[C(fn=lambda x: x[0], lower=6.5, upper=8.5)]), 6.5)
