import sys, json, numpy as np, time
from cases import *
R = int(sys.argv[1]); names = list(CASES); 
part, nparts = int(sys.argv[2]), int(sys.argv[3])
for idx in range(part, len(names), nparts):
    name = names[idx]; c = CASES[name]; t0 = time.time()
    truth, y = simulate(c, R, 1000+idx); f = ref_fit(c, truth, y); lt = L(truth)
    k = 1 if c.get("free_ic") and not c["joint"] else f.p
    row = {}
    for meth in ("fd", "gauss_newton"):
        sd, nu = f.laplace(meth, reported=k); lo, hi = f.interval(sd, nu)
        row[meth] = [round(100*float(v), 1) for v in ((lo <= lt[:, :k]) & (lt[:, :k] <= hi)).mean(0)]
        row[meth+"_nan"] = int((~np.isfinite(sd)).any(1).sum())
    sd0, _ = f.laplace("fd", correct=False, reported=k)
    row["naive 1.96"] = [round(100*float(v), 1) for v in (abs(lt[:, :k]-f.theta[:, :k]) <= 1.96*sd0).mean(0)]
    if k == f.p:
        g, nu = f.laplace("gauss_newton"); g0, _ = f.laplace("gauss_newton", correct=False)
        row["profile"] = [round(100*float(f.profile_covers(i, lt[:, i], nu[:, i], (g[:, i]/g0[:, i])**2).mean()), 1) for i in range(f.p)]
    print(json.dumps({"case": name, "params": c["names"][:k], "R": R, **row, "s": round(time.time()-t0, 1)}), flush=True)
