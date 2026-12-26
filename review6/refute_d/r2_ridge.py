"""Finding 2. Reference: enumeration of every pair with log det computed by numpy from the 2x2 Jacobian of the pair,
|det J|, which a change of the unit of k multiplies by one constant for every design."""
import os, sys, itertools
sys.path.insert(0, os.environ.get("AQ_ROOT", "/home/user/aquakin"))
import numpy as np, aquakin
print(aquakin.__file__)
t = np.array([1., 2., 4., 8., 12., 24., 36., 48.])  # hours
k, A = .05, 1.; s = .02   # 1/h
J = np.c_[-A*t*np.exp(-k*t), np.exp(-k*t)]/s
def best(b, crit, U):
    d = {}
    for c in itertools.combinations(range(8), b):
        M = (J[list(c)]*U).T @ (J[list(c)]*U); d[c] = np.linalg.slogdet(M)[1] if crit == "D" else -np.trace(np.linalg.inv(M))
    c = max(d, key=d.get); return c, d
for crit in ("D", "A"):
  for b in (2, 3):
    for lab, per in (("1/s", 3600.), ("1/min", 60.), ("1/h", 1.), ("1/d", 1/24)):
        U = np.array([per, 1.])   # k_unit = k/per, so dy/dk_unit = per dy/dk
        c, d = best(b, crit, U); F = np.einsum("ci,cj->cij", J*U, J*U)
        g = aquakin.design_from_candidates(F, budget=b, criterion=crit); n = tuple(g.selected)
        eff = np.exp((d[n]-d[c])/2) if crit == "D" else d[c]/d[n]
        print(f"{crit} budget {b} k in {lab:5s} got {t[list(n)]} ({g.method}, regularized={g.regularized}, efficiency vs bound {g.efficiency:.3f}) right {t[list(c)]} true efficiency {eff:.3f}")
