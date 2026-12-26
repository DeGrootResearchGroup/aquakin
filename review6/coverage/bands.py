"""Pointwise coverage of the true curve, and of a new measurement, by the 95 % predictive
band, for the documented recipe (rates drawn from the Laplace posterior in log space, Student-t
with an estimated noise; pools held at the fitted C0). 200 draws as the default.
python bands.py R"""
import sys, json, numpy as np
from cases import *
R = int(sys.argv[1]); D = 200
rng = np.random.default_rng(5)
def cov_of(f, c, k):
    J, sg = f.jac(f.theta), f.noise(f.theta)
    H = np.einsum("rnmp,rnmq,rm->rpq", J, J, 1/sg**2)
    nu = f.n[:, 0]-f.p if c["est"] else np.full(f.R, np.inf)
    if c["est"]: H = H*(nu/f.n[:, 0])[:, None, None]
    return np.linalg.inv(H[:, :k, :k]) if not c.get("joint") else np.linalg.inv(H), nu
for name in ["decay n=8, sigma given", "decay n=6, sigma estimated", "decay n=4, sigma estimated", "chain 2 rates n=10x2, sigma given",
             "k and pool n=8, include_ic, sigma given", "k and pool n=8, include_ic, sigma estimated"]:
    c = CASES[name]; truth, y = simulate(c, R, 77); f = ref_fit(c, truth, y); C, nu = cov_of(f, c, f.p)
    true = c["f"](L(truth))
    def band(joint):
        A = np.linalg.cholesky(C); curves = []
        for _ in range(D):
            s = np.einsum("rij,rj->ri", A, rng.standard_normal((R, f.p)))
            if c["est"]: s = s*np.sqrt(nu/rng.chisquare(nu))[:, None]
            if not joint: s[:, 1:] = 0          # the pool stays at its fitted value
            curves.append(c["f"](f.theta+s))
        return np.percentile(np.array(curves), [2.5, 97.5], axis=0)
    rows = {"as the package draws": band(not c.get("free_ic"))}
    if c.get("free_ic"): rows["pools drawn too"] = band(True)
    new = true+rng.standard_normal(true.shape)*np.asarray(c["noise"])
    for lab, (lo, hi) in rows.items():
        cv = 100*((lo <= true) & (true <= hi)).mean(0); nw = 100*((lo <= new) & (new <= hi)).mean(0)
        print(json.dumps({"case": name, "band": lab, "true curve": np.round(cv.T, 1).tolist(), "new measurement": np.round(nw.T, 1).tolist()}), flush=True)
