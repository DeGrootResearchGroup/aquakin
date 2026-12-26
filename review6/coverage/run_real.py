"""aquakin's own calibrate on the same simulated data sets, compared with the reference
fit replicate by replicate: python run_real.py n_replicates part nparts"""
import sys, json, warnings
from models import *
import models, numpy as np, aquakin
from aquakin import *
from cases import *
R, part, nparts = map(int, sys.argv[1:4]); names = list(CASES)
opt = sys.argv[4] if len(sys.argv) > 4 else "lbfgsb"; meth = sys.argv[5] if len(sys.argv) > 5 else "fd"
warnings.simplefilter("ignore")
for idx in range(part, len(names), nparts):
    if len(sys.argv) > 6 and sys.argv[6] not in names[idx]: continue
    name = names[idx]; c = CASES[name]; truth, y = simulate(c, 5000, 1000+idx); truth, y = truth[:R], y[:R]
    f = ref_fit(c, truth, y); joint = bool(c.get("joint")); k = 1 if c.get("free_ic") and not joint else f.p
    sd, nu = f.laplace(meth, reported=k); lo, hi = f.interval(sd, nu)
    m = load(getattr(models, c["model"])); r = BatchReactor(m, m.default_conditions())
    rates = [n for n in c["names"] if not n.startswith("ic")]
    cuts = np.cumsum([len(t) for t in c["t"]])[:-1]; many = len(c["t"]) > 1
    worst = np.zeros(4)
    for i in range(R):
        ys = np.split(y[i], cuts)
        fit = calibrate(r, c["C0"] if many else c["C0"][0], ys if many else ys[0], c["t"] if many else c["t"][0], rates,
            transforms={n: "positive_log" for n in rates}, observed_species=c["obs"], loss="nll",
            sigma="estimate" if c["est"] else np.asarray(c["noise"]), optimizer=OptimizerConfig(method=opt),
            laplace=LaplaceConfig(method=meth, include_ic=joint), free_ic=FreeICConfig(species=c["free_ic"]) if c.get("free_ic") else None,
            priors=PriorConfig(extra={"r1.k": c["prior"]}) if "prior" in c else None)
        iv = np.log(np.array(list(fit.intervals().values())))
        th = np.log([fit._fitted_value(n) for n in c["names"][:k]])
        dof = np.array(list(fit.degrees_of_freedom.values()))
        e = [np.max(abs(th-f.theta[i, :k])/sd[i]), np.max(abs(iv[:, 0]-lo[i])/sd[i]), np.max(abs(iv[:, 1]-hi[i])/sd[i]),
             np.max(np.where(np.isinf(dof), np.where(np.isinf(nu[i]), 0, 9), abs(dof/nu[i]-1)))]
        worst = np.maximum(worst, e)
    print(json.dumps({"case": name, "R": R, "max |diff| in sd: estimate, low, high; dof rel": [float(f"{v:.1e}") for v in worst]}), flush=True)
