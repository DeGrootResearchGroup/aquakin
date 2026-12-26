"""Finding 4 on HEAD: what the unreadable folder holds."""
from base import *
import glob
m = model(); r = aquakin.BatchReactor(m, m.default_conditions()); t = np.linspace(.3, 6, 25); g = np.random.default_rng(2)
a = exact(t, .6, .2, 20.)[:, 0]; y = np.stack([a+.2*g.normal(size=25), a+1.5*g.normal(size=25)], 1)
f, w = fit(r, m.default_concentrations(), y, t, ["k"], observed_species=["A", "A"], loss="nll", sigma="estimate")
p = tempfile.mkdtemp()+"/fit"; f.save(p)
for x in ("fit.yaml", "noise_information.csv"): print("--", x); print(open(p+"/"+x).read())
