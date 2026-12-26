from common import *
m = load(); r = aquakin.PlugFlowReactor(m, m.default_conditions(), n_points=20, length=20., velocity=2.)
t = np.linspace(.5, 10, 8); y = chain(t, (.5, .3, .1), (10, 1, 0))[:, 0]
for me in ("through_solve", "stable"):
    try: print(me, aquakin.calibrate(r, np.array([10., 1, 0]), y, t, ["k1"], observed_species=["A"], diff=aquakin.DifferentiationConfig(method=me), laplace=False).params_named)
    except Exception as e: print(me, type(e).__name__, str(e)[:200])
