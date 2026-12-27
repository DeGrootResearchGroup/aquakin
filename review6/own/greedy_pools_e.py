"""Efficiency of every heuristic method against listing all designs: 40 random pools per criterion and kind, AQ_ROOT's code."""
import sys, os, itertools; sys.path.insert(0, os.environ["AQ_ROOT"])
import numpy as np, warnings; warnings.simplefilter("ignore")
import aquakin; from aquakin import design_from_candidates as dfc
kind, crits = sys.argv[1], sys.argv[2].split(","); N = int(sys.argv[3]); p, nc, b = 3, 8, 4
def val(M, c):
    w = np.linalg.eigvalsh(M / np.sqrt(np.outer(np.diag(M), np.diag(M))))
    if w[0] < 1e-9: return -np.inf
    return {"D": lambda: np.linalg.slogdet(M)[1], "A": lambda: -np.trace(np.linalg.inv(M)), "E": lambda: np.linalg.eigvalsh(M)[0], "modified_E": lambda: -np.linalg.cond(M)}[c]()
DESIGNS = [np.bincount(s, minlength=8) for k in range(1, 9) for s in itertools.combinations_with_replacement(range(8), k)]
eff = lambda v, best, c: np.exp((v-best)/p) if c == "D" else best/v if c in ("A", "modified_E") else v/best
for c in crits:
    for m in ("greedy", "exchange"):
        E = []
        for j in range(N):
            r = np.random.default_rng(j); J = r.standard_normal((nc, p))
            if kind == "sizes": J = J*10**r.uniform(-1.5, 1.5, (nc, 1))
            if kind == "params": J = J*np.array([1, 30., 1000.])
            cost = r.uniform(.5, 2, nc) if kind == "costs" else np.ones(nc); B = 4.
            F = np.einsum("ci,cj->cij", J, J); best = -np.inf
            S = np.array(DESIGNS); S = S[S@cost <= B+1e-9]; Ms = np.einsum("kc,cij->kij", S, F); dg = np.sqrt(np.einsum("kii->ki", Ms))+1e-300
            ok = np.linalg.eigvalsh(Ms/dg[:, :, None]/dg[:, None])[:, 0] > 1e-9; Ms = Ms[ok]
            best = (np.linalg.slogdet(Ms)[1] if c == "D" else -np.trace(np.linalg.inv(Ms), axis1=1, axis2=2) if c == "A" else -np.linalg.cond(Ms) if c == "modified_E" else np.linalg.eigvalsh(Ms)[:, 0]).max()
            d = dfc(F, budget=B, criterion=c, method=m, costs=cost if kind == "costs" else None)
            E.append(eff(val(np.einsum("c,cij->ij", d.counts, F), c), best, c))
        E = np.array(E); print(kind, c, m, f"mean {E.mean():.3f} worst {E.min():.3f} best in {(E > 1-1e-9).sum()} of {N}", flush=True)
