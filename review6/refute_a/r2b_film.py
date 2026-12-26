"""Finding 2 on a use the reactor is made for: fixed biomass X in the film eats A from the bulk, no feed.
Reference: my own method-of-lines film (finite volumes, SciPy LSODA), true k = 40."""
from base import *
from scipy.integrate import solve_ivp
Y2 = """
model: {name: ax, version: "1.0", description: "A eaten by X", references: []}
species:
  - {name: A, description: a, units: g/m3, default_concentration: 20.0, phase: soluble}
  - {name: X, description: x, units: g/m3, default_concentration: 0.0, phase: particulate}
conditions:
  - {name: T, description: temp, units: K, default: 293.15}
parameters:
  k: {value: 20.0, units: "1/d", transform: positive_log}
reactions:
  - {name: r, description: one, rate: "k * [X] / 1000 * [A] / (1 + [A])", stoichiometry: {A: -1}}
"""
p = tempfile.mkdtemp()+"/x.yaml"; open(p, "w").write(Y2); m = aquakin.load_model_from_file(p)
n, L, av, Df, bl = 6, 6e-4, 200., 1e-4, 1e-4; t = np.linspace(.01, .12, 9)
def ref(k, X0):
    dz = L/n
    def f(_, y):
        S = y[1:]; fl = np.empty(n+1); fl[0] = (y[0]-S[0])/(bl/Df+dz/2/Df); fl[1:-1] = Df*(S[:-1]-S[1:])/dz; fl[-1] = 0
        rx = lambda s: k*X0/1000*s/(1+s)
        return np.r_[-av*fl[0]-rx(y[0]), (fl[:-1]-fl[1:])/dz-rx(S)]
    return solve_ivp(f, (0, t[-1]), np.full(n+1, 20.), "LSODA", t, rtol=1e-9, atol=1e-10).y[0]
print(aquakin.__version__, aquakin.__file__)
r = aquakin.BiofilmReactor(m, m.default_conditions(), n_layers=n, thickness=L, area_per_volume=av, diffusivity=Df, boundary_layer=bl)
C0 = np.array([20., 3000.]); y = ref(40., 3000.)
print("aquakin solve against mine", abs(np.asarray(r.solve(C0, (0., t[-1]), t, params=np.array([40.])).C[:, 0])-y).max(), y.round(2))
for me in ("through_solve", "stable"):
    f, w = fit(r, C0, y[:, None], t, ["k"], observed_species=["A"], loss="nll", sigma=.2, diff=aquakin.DifferentiationConfig(method=me))
    print(me, f and (f.params_named, f.params_named_std, f.converged, f.loss), "right 40", w)
f, w = fit(r, C0, y[:, None], t, ["k"], observed_species=["A"], loss="nll", sigma=.2, diff=aquakin.DifferentiationConfig(check_finite=False))
print("DifferentiationConfig(check_finite=False)", f and f.params_named)
