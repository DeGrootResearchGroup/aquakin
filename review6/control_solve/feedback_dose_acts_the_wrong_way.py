"""The feedback dose of DosingUnit's own docstring never doses.

What the user does: writes the docstring's example, a carbon dose that holds SNO at 1 in the anoxic
tank (DosingUnit("carbon", reagent, setpoint=1.0, measured_species="SNO", sensor="anoxic",
flow_max=5.0)), every tuning value left at its default.
RIGHT: the docstring says the controller 'manipulates the dose flow to hold setpoint'. SNO is above the
setpoint without a dose, and carbon lowers it, so the dose must rise until SNO = 1 g/m3. The fixed-dose
runs below bracket the dose that does it (independent of the controller); Kp=-1 finds the same dose.
GOT: with the default Kp=+1 the error (1 - SNO) is negative, so the output is driven to 0: no dose."""
from common import *
from aquakin import Aeration
m = aquakin.load_model("asm1")
def build(**dose):
    p = Plant("p", time_unit="d")
    p.add_unit(DosingUnit("carbon", Reagent.from_species(m, SS=400000.0, label="methanol"), **dose))
    p.add_unit(MixerUnit("mix", ["f", "ras", "ir"], m))
    p.add_unit(CSTRUnit("anoxic", m, volume=2000., input_port_names=["in"], conditions={"T": 288.15}))
    p.add_unit(CSTRUnit("aerobic", m, volume=4000., input_port_names=["in"], conditions={"T": 288.15}, aeration=Aeration(kla=240.)))
    p.add_unit(SetpointSplitter("sp", m, {"ir": 50000.}, remainder_port="cl")); p.add_unit(IdealClarifier("clar", m, underflow_Q=18846.)); p.add_unit(SetpointSplitter("sl", m, {"ras": 18446.}, remainder_port="was"))
    p.add_influent("feed", m.influent({"SI": 30., "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17, "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.}, Q=18446.), to="mix.f")
    for a, b in [("mix","carbon"),("carbon","anoxic"),("anoxic","aerobic"),("aerobic","sp"),("sp.ir","mix.ir"),("sp.cl","clar"),("clar.underflow","sl"),("sl.ras","mix.ras")]: p.connect(a, b)
    return p
fb = dict(setpoint=1.0, measured_species="SNO", sensor="anoxic", flow_max=5.0)
def show(lab, **d):
    p = build(**d)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); r = p.steady_state()
    y = r.state; sno = float(p.states_by_unit(y)["anoxic"][m.species_index["SNO"]]); q = d.get("flow", None)
    if q is None: q = float(list(p.signals_at(0., y).values())[0])
    print(f"{lab:32s} converged {r.converged}  dose {q:.3f} m3/d  anoxic SNO {sno:.3f}  warnings {[str(x.message)[:80] for x in w]}", flush=True)
show("GOT  docstring example", **fb)
for q in (0., 1., 2., 3.): show(f"fixed dose {q}", flow=q)
show("RIGHT Kp=-1", Kp=-1.0, **fb)
