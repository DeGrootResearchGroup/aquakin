"""optimize_design of this tree beside main's (old_design.py) from the same starts: random smooth 2-D objectives with walls,
dips and limits, of ordinary size. Counts where either is worse by more than 1e-5 of the range, or a flag is wrong."""
import sys, os; sys.path[:0] = [os.environ["AQ_ROOT"], os.environ["OLD"]]
import numpy as np, jax.numpy as jnp, warnings; warnings.simplefilter("ignore")
import aquakin, old_design as O
from aquakin import optimize_design as od, Constraint as C
part, parts, N = map(int, sys.argv[1:4]); G = np.stack(np.meshgrid(*[np.linspace(0, 1, 401)]*2), -1).reshape(-1, 2)
res = dict(n=0, new_worse=[], old_worse=[], new_flag=[], old_flag=[], new_fail=0, old_fail=0)
for j in range(part, N, parts):
    rng = np.random.default_rng(j); c = rng.uniform(0, 1, (3, 2)); a = rng.uniform(-1, 1, 3); k = rng.uniform(5, 60); s = rng.choice([-1, 1]); h = rng.uniform(.2, .9); wall = rng.random() < .6; lim = rng.uniform(.3, 1.4); con = rng.random() < .6; ns = int(rng.choice([1, 1, 4]))
    f = lambda x, m=jnp: (m.exp(k*(s*(x[0]-h))) if wall else 0)+sum(a[i]*m.exp(-6*((x[0]-c[i, 0])**2+(x[1]-c[i, 1])**2)) for i in range(3))+.5*(x[1]-c[0, 0])**2
    g = lambda x, m=jnp: x[0]+x[1]**2+(m.exp(20*(x[1]-1)))
    rs = []; x0 = rng.uniform(0, 1, 2)
    for fn, Cn in ((od, C), (O.optimize_design, O.Constraint)):
        r = fn(f, [(0, 1), (0, 1)], constraints=[Cn(fn=g, upper=lim)] if con else (), n_starts=ns, x0=None if ns > 1 else x0)

        rs.append(r)
    res["n"] += 1; v = f(G.T, np); ok = g(G.T, np) <= lim if con else np.ones(len(G), bool); rg = np.quantile(v[ok], .9)-v[ok].min()
    d = (rs[0].objective-rs[1].objective)/rg
    over = [float(g(r.x, np))/lim-1 if con else 0 for r in rs]
    if d > 1e-5: res["new_worse"].append((j, float(f"{d:.1e}"), wall, ns, rs[0].success, rs[1].success, over))
    if d < -1e-5: res["old_worse"].append((j, float(f"{-d:.1e}"), rs[1].success))
    for r, o, lab in zip(rs, over, ("new_flag", "old_flag")):
        if r.feasible != (o <= 1.01e-4): res[lab].append((j, r.feasible, o))
    res["new_fail"] += not rs[0].success; res["old_fail"] += not rs[1].success
print(res)
