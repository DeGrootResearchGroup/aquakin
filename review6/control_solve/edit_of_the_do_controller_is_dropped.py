"""An in-place edit of the controller the plant made for Aeration(do_setpoint=...).

The user edits plant.units["tank_aeration"].setpoint = 1.0, as any other unit's setting is edited.
RIGHT: DO held at 1.0 (the loop has integral action, so the DO settles at the setpoint, and signals_at
     /parameter override '"tank_aeration.setpoint": 1.0' gives it). GOT: DO after the edit."""
from common import *
from aquakin import Aeration
m = aquakin.load_model("asm1")
p = Plant("p", time_unit="d")
p.add_unit(CSTRUnit("tank", m, volume=1333., input_port_names=["in"], conditions={"T": 293.15}, aeration=Aeration(do_setpoint=2.0)))
p.add_influent("f", m.influent({"SI": 30., "SS": 69.5, "XS": 202., "XB_H": 28., "SNH": 31., "SALK": 7.}, Q=2000.), to="tank.in")
so = lambda s: float(s.stream("tank.out").C_named("SO")[-1]) if hasattr(s, "stream") else float(p.stream(s, "tank.out").C_named("SO")[-1])
kw = dict(t_span=(0., 5.))
print("built", so(p.solve(**kw)))
print("by parameter: RIGHT", so(p.solve(params=p.parameter_values({"tank_aeration.setpoint": 1.0}), **kw)))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    p.units["tank_aeration"].setpoint = 1.0
    s = p.solve(**kw)
print("in place: GOT", so(s), "setpoint now", p.units["tank_aeration"].setpoint, "warnings", [str(x.message)[:100] for x in w])
