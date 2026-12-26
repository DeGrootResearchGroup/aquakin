"""One species measured by two instruments (observed_species=["A","A"]), or one plant channel observed twice:
the fit is right, but save keys the noise by output name, so one column is lost."""
from common import *
m = load(); r = aquakin.BatchReactor(m, m.default_conditions(), settings=TIGHT)
t = np.linspace(.5, 10, 30); g = np.random.default_rng(0); C0 = np.array([10., 1, 0])
a = chain(t, (.5, .3, .1), C0)[:, 0]
y = np.stack([a + .1*g.normal(size=30), a + 1.*g.normal(size=30)], 1)
for lap in (False, True):
    f = aquakin.calibrate(r, C0, y, t, ["k1"], observed_species=["A", "A"], loss="nll", sigma="estimate", laplace=lap)
    d = tempfile.mkdtemp()+"/x"; f.save(d)
    try: print("laplace", lap, "loaded sigma_estimate: got", aquakin.load_calibration(d).sigma_estimate, "right", f.sigma_estimate)
    except ValueError as e: print("laplace", lap, "load_calibration: got", str(e)[:200], "| right", f.sigma_estimate)
