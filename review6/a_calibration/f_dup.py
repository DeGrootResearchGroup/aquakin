"""One species measured by two instruments: observed_species=["A","A"], sigma="estimate", saved and loaded."""
from common import *
m = load(); r = aquakin.BatchReactor(m, m.default_conditions(), settings=TIGHT)
t = np.linspace(.5, 10, 30); g = np.random.default_rng(0); C0 = np.array([10., 1, 0])
a = chain(t, (.5, .3, .1), C0)[:, 0]
y = np.stack([a + .1*g.normal(size=30), a + 1.*g.normal(size=30)], 1)
f = aquakin.calibrate(r, C0, y, t, ["k1"], observed_species=["A", "A"], loss="nll", sigma="estimate")
print("fit", f.sigma_estimate, f.params_named_std)
d = tempfile.mkdtemp()+"/x"; f.save(d); print(open(d+"/fit.yaml").read())
l = aquakin.load_calibration(d); print("got", l.sigma_estimate, "right", f.sigma_estimate)
