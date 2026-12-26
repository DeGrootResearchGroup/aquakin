"""IFASUnit with Aeration(do_setpoint=...) in the default solve (#1921 item 5). RIGHT: DO held at the
setpoint 2.0 (integral action), and equal to the dense solve."""
from common import *
from aquakin import Aeration, IntegratorConfig
m = aquakin.load_model("asm1")
def build(n=4):
    p = Plant("p", time_unit="d")
    p.add_unit(IFASUnit("tank", m, volume=1000., input_port_names=["in"], specific_surface_area=500., fill_fraction=.4, biofilm_thickness=5e-4, n_layers=n, conditions={"T": 293.15}, aeration=Aeration(do_setpoint=2.0)))
    p.add_influent("f", m.influent({"SI": 30., "SS": 69.5, "XS": 202., "XB_H": 28., "SNH": 31., "SALK": 7.}, Q=2000.), to="tank.in")
    return p
for lab, kw in (("default", {}), ("dense", dict(integrator=IntegratorConfig(colored_jacobian=False))), ("forward_fast", dict(forward_fast=True))):
    try:
        p = build(); s = p.solve((0., 2.), **kw); print(lab, p.initial_state().size, "GOT SO", float(p.stream(s, "tank.out").C_named("SO")[-1]))
    except Exception as e: print(lab, "ERR", type(e).__name__, str(e)[:250])
try: print("steady", build().steady_state().converged)
except Exception as e: print("steady ERR", type(e).__name__, str(e)[:200])
