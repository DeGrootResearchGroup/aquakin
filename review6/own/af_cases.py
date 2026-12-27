"""The cases AF broke optimize_design with, and relatives, each on the tree AQ_ROOT names."""
import sys, os; sys.path.insert(0, os.environ["AQ_ROOT"])
import numpy as np, jax.numpy as jnp, warnings; warnings.simplefilter("ignore")
import aquakin
from aquakin import optimize_design as od, Constraint as C
print(aquakin.__file__); inf = np.inf
def show(lab, right, f, b, **k):
    try: r = od(f, b, **k); print(f"{lab}: x {np.round(r.x, 5)} obj {r.objective:.6g} feas {r.feasible} ok {r.success} nit {r.n_iter} | right {right}", flush=True)
    except Exception as e: print(lab, type(e).__name__, str(e)[:80])
q = lambda x: (x[0]-3)**2
show("(0, inf) x0 1", 3, q, [(0, inf)], x0=[1.]); show("(-inf, inf) x0 1", 3, q, [(-inf, inf)], x0=[1.]); show("(-inf, inf) x0 0", 3, q, [(-inf, inf)], x0=[0.])
show("(0, 1e30) x0 1", 3, q, [(0, 1e30)], x0=[1.]); show("(-inf, 2)", 2, q, [(-inf, 2)], x0=[-5.])
show("(0, inf) x 1e-9", 3e-9, lambda x: (x[0]*1e9-3)**2, [(0, inf)], x0=[1e-9])
w = lambda x: jnp.exp(60*(x[0]-.5))+(x[0]-.3)**2+(x[1]-.7)**2; B = [(0, 1), (0, 1)]
for n in (1, 8): show(f"wall, {n}", "6.1e-6 (.3, .7)", w, B, n_starts=n); show(f"wall*1e-9, {n}", "6.1e-15", lambda x: 1e-9*w(x), B, n_starts=n)
for n in (1, 8): show(f"exp40, {n}", 1, lambda x: jnp.exp(40*x[0])+1000*(x[1]-.3)**2, B, n_starts=n)
z = C(fn=lambda x: jnp.exp(30*x[0])+.5, upper=0.)
for n in (1, 16): show(f"exp <= 0, {n}", "infeasible", lambda x: x[0], [(0, 1)], constraints=[z], n_starts=n)
show("0 limit, small", 1.5, lambda x: x[0], [(0, 2)], constraints=[C(fn=lambda x: 1e-9*(x[0]-1.5), lower=0.)])
show("Monod wall", "about .0475", lambda x: x[0], [(0, 1000)], constraints=[C(fn=lambda x: 100*(1-x[0]/(.0025+x[0])), upper=5.)])
show("rosenbrock", "(1, 1)", lambda x: (1-x[0])**2+100*(x[1]-x[0]**2)**2, [(-5, 5), (-5, 5)], x0=[-1.2, 1.])
show("start at the top", 0, lambda x: jnp.exp(200*x[0])+x[0], [(-1, 1)], x0=[1.])
