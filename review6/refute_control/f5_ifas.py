"""F5: at which size the default solve fails, that an open-loop kLa works, and the steady state."""
from rc import *
m = aquakin.load_model("asm1")
def build(n, aer, extra=0):
    p = Plant("p", time_unit="d"); p.add_unit(IFASUnit("tank", m, volume=1000., input_port_names=["in"], specific_surface_area=500., fill_fraction=.4, biofilm_thickness=5e-4, n_layers=n, conditions={"T": 293.15}, aeration=aer))
    p.add_influent("f", m.influent({"SI": 30., "SS": 69.5, "XS": 202., "XB_H": 28., "SNH": 31., "SALK": 7.}, Q=2000.), to="tank.in")
    for i in range(extra): p.add_unit(CSTRUnit(f"c{i}", m, volume=300., input_port_names=["in"], conditions={"T": 293.15})); p.connect("tank.out" if i == 0 else f"c{i-1}", f"c{i}")
    return p
cl = Aeration(do_setpoint=2.0)
for lab, a in (("DO loop, 2 layers", (2, cl)), ("DO loop, 3 layers", (3, cl)), ("DO loop, 2 layers + 1 tank", (2, cl, 1)), ("fixed kLa, 4 layers", (4, Aeration(kla=100.)))):
    try:
        p = build(*a); n = p.initial_state().size; s = p.solve((0., 1.)); print(lab, "states", n, "SO", float(p.states_by_unit(s.state[-1])["tank"].ravel()[m.species_index["SO"]]), flush=True)
    except Exception as e: print(lab, "states", n, type(e).__name__, str(e)[:70], flush=True)
p = build(4, cl); ix = m.species_index
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); r = p.steady_state()
b = np.asarray(p.states_by_unit(r.state)["tank"]).ravel()[:13]
print("steady", {k: getattr(r, k) for k in ("converged", "residual", "residual_norm", "n_iterations", "method") if hasattr(r, k)}, "SO", b[ix["SO"]], "SS", b[ix["SS"]], [str(x.message)[:200] for x in w], flush=True)
if "v060" not in ROOT:
    y = p.solve((0., 100.), integrator=IntegratorConfig(colored_jacobian=False)).state[-1]; b = np.asarray(p.states_by_unit(y)["tank"]).ravel()[:13]; print("dense 100 d: SO", b[ix["SO"]], "SS", b[ix["SS"]], "max|dy|", float(abs(p._rhs(0., y, p.default_parameters())).max()))
