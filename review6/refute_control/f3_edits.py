"""F3: which edits of derived controllers are kept; and of a PIController the user added; Aeration route."""
from rc import *
m = aquakin.load_model("asm1")
def P(kind):
    p = Plant("p", time_unit="d"); aer = Aeration(do_setpoint=2.0) if kind != "own" else Aeration(kla_signal="u")
    p.add_unit(CSTRUnit("tank", m, volume=1333., input_port_names=["in"], conditions={"T": 293.15}, aeration=aer))
    if kind == "own":
        p.add_unit(PIController(name="tank_aeration", model=m, measured_species="SO", setpoint=2.0, Kp=25., Ti=0.002, signal_name="u", Tt=0.001, offset=120., out_min=0., out_max=360.)); p.connect("tank.out", "tank_aeration.measured")
    p.add_influent("f", m.influent({"SI": 30., "SS": 69.5, "XS": 202., "XB_H": 28., "SNH": 31., "SALK": 7.}, Q=2000.), to="tank.in"); return p
def so(p, **k):
    s = p.solve((0., 5.), **k); return round(float(s.C_named("tank", "SO")[-1]) if False else float(p.states_by_unit(s.state[-1])["tank"][m.species_index["SO"]]), 4)
def run(lab, kind, edit, first=True):
    p = P(kind)
    try:
        if first: so(p)
        else: p.initial_state()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); edit(p); v = so(p)
        print(f"{lab:44s} SO {v}  setpoint read back {p.units['tank_aeration'].setpoint} warnings {len(w)}", flush=True)
    except Exception as e: print(lab, type(e).__name__, str(e)[:150])
run("derived controller, after a solve", "aer", lambda p: setattr(p.units["tank_aeration"], "setpoint", 1.))
run("derived controller, after initial_state only", "aer", lambda p: setattr(p.units["tank_aeration"], "setpoint", 1.), False)
run("Aeration of the tank replaced", "aer", lambda p: setattr(p.units["tank"], "aeration", Aeration(do_setpoint=1.)))
run("own PIController", "own", lambda p: setattr(p.units["tank_aeration"], "setpoint", 1.))
