"""The same SLSQP problem on the scipy reference instead of the reactor (no aquakin): 500 starts, many scales.
'v0' = main (|log det F at the start|, natural parameters, unit of the clock), 'fixed s' = divided by s (1 = the PR), 'step d' = the
first step held to d of the window."""
import sys, numpy as np
from scipy.optimize import minimize
from problems import P, Ref
def slsqp(p, dJ, ref, st, rule, tolabs=True):
    lo, hi = p["win"]; sp = hi-lo; n = p["n"]
    def f(x):
        t = lo+sp*np.clip(x, 0, 1); J = ref.sp(t); F = np.einsum("iot,jot->ij", J, J); Fi = np.linalg.inv(F)
        return np.linalg.slogdet(F)[1], 2*sp*np.einsum("ij,iot,jot->t", Fi, J, dJ(t))
    x0 = (st-lo)/sp; v, g = f(x0); k, a = rule
    s = {"v0": lambda: max(1., abs(v+a)), "fixed": lambda: a, "step": lambda: max(1., abs(g).max()/a)}[k]()
    A = np.eye(n)[1:]-np.eye(n)[:-1]
    r = minimize(lambda x: tuple(-z/s for z in f(x)), x0, jac=True, method="SLSQP", bounds=[(0, 1)]*n, options={"maxiter": 100, "ftol": 1e-9/(s if k == "step" else 1)},
        constraints=[{"type": "ineq", "fun": lambda x: sp*(A@x)-p["gap"], "jac": lambda x: sp*A}])
    return f(np.clip(r.x, 0, 1))[0], r.nfev, abs(g).max()
N = int(sys.argv[1]); day = 2*np.log(86400)
print("problem | median max|g0| | " + " | ".join(["v0 d", "v0 s"]+[f"/{s}" for s in (1, 3, 10, 30)]+[f"step{d}" for d in (.03, .1, .3)]))
for name, p in P.items():
    ref = Ref(p); dJ = ref.sp.derivative(); lo, hi = p["win"]; k, gp = p["n"], p["gap"]*1.001; rng = np.random.default_rng(77)
    S = np.sort(rng.uniform(lo, hi-(k-1)*gp, (N, k)), 1)+gp*np.arange(k)
    c = -2*sum(np.log(p["th"])); m = sum(p["per_time"])
    rules = [("v0", c), ("v0", c+m*day)]+[("fixed", s) for s in (1, 3, 10, 30)]+[("step", d) for d in (.03, .1, .3)]
    V = np.zeros((N, len(rules))); E = V.copy(); G = np.zeros(N)
    for i, st in enumerate(S):
        for j, r in enumerate(rules):
            try: V[i, j], E[i, j], G[i] = slsqp(p, dJ, ref, st, r)
            except np.linalg.LinAlgError: V[i, j] = -99
    g = np.exp((V-max(V.max(), ref.best()[0]))/2) >= .99
    print(name, "| %.1f |" % np.median(G), " | ".join(f"{100*a:.0f}% ({e:.0f})" for a, e in zip(g.mean(0), E.mean(0))), flush=True)
