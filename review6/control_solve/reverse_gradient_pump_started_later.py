"""Default reverse-mode sensitivity of an ASM1 plant whose wastage pump starts on day 12.

What the user does: four ASM1 tanks, an ideal clarifier with RAS, wastage pumped to an aerobic
digester tank by a schedule '300*step(t-12)' (or by a controller's signal that is 0 until then).
65 states, so the coloured backward Jacobian is chosen by default. No option is set.
Calls plant.dynamic_sensitivity(output_fn=..., wrt=["asm1.<decay>.bH"]) (mode="reverse", the default).

RIGHT: (a) central finite differences of plant.solve, two steps; (b) dynamic_sensitivity(mode="forward").
GOT:   the default reverse-mode call. (c) the same with colored_jacobian=False shows the cause.
Output: the digester's heterotrophs XB_H on day 15."""
from common import *
from aquakin import IntegratorConfig, Aeration
import sys
def build(m, signal=False, start="12"):
    p = Plant("p", time_unit="d")
    p.add_unit(MixerUnit("mix", ["f", "ras"], m))
    for i in range(1, 5): p.add_unit(CSTRUnit(f"t{i}", m, volume=1000., input_port_names=["in"], conditions={"T": 288.15}, aeration=Aeration(kla=200.) if i > 1 else None))
    p.add_unit(CSTRUnit("digester", m, volume=1000., input_port_names=["in", "wash"], conditions={"T": 288.15}, aeration=Aeration(kla=100.)))
    p.add_unit(IdealClarifier("clar", m, underflow_Q=9300.))
    law = f"300*step(t-{start})"
    if signal:
        p.add_unit(SetpointSplitter("sl", m, {}, remainder_port="ras", flow_signals={"was": "q"})); p.add_unit(ExpressionController("c", signal_name="q", law=law))
    else: p.add_unit(SetpointSplitter("sl", m, {"was": law}, remainder_port="ras"))
    feed = {"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17, "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
    p.add_influent("feed", m.influent(feed, Q=9223.), to="mix.f")
    p.add_influent("water", m.influent({"SALK": 7.0}, Q=20.), to="digester.wash")
    for a, b in [("mix","t1"),("t1","t2"),("t2","t3"),("t3","t4"),("t4","clar"),("clar.underflow","sl"),("sl.ras","mix.ras"),("sl.was","digester.in")]: p.connect(a, b)
    return p
if __name__ == "__main__":
    m = aquakin.load_model("asm1")
    names = [n for n in build(m).parameter_names() if n.endswith("bH")]; print(names, "states", build(m).initial_state().size)
    for signal in (False,):
        p = build(m, signal); p.initial_state(); i = p._state_layout["digester"][0] + m.species_index["XB_H"]; k = p.parameter_index(names[0]); P0 = p.default_parameters()
        out = lambda s: s.state[-1][i:i+1]
        kw = dict(output_fn=out, t_span=(0., 15.), wrt=names)
        fd = []
        for h in (3e-2, 1e-2):
            v = [float(p.solve(t_span=(0., 15.), params=P0.at[k].multiply(1+s*h), rtol=1e-8).state[-1][i]) for s in (1, -1)]
            fd.append((v[0]-v[1])/(2*h*float(P0[k])))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            g = float(p.dynamic_sensitivity(**kw)[0, 0])
        gf = float(p.dynamic_sensitivity(mode="forward", **kw)[0, 0])
        gd = float(p.dynamic_sensitivity(integrator=IntegratorConfig(colored_jacobian=False), **kw)[0, 0])
        print(f"{'controller signal' if signal else 'schedule'}: RIGHT fd {fd} forward {gf:.4f} | GOT {g:.4f} | dense {gd:.4f} | warnings {[str(x.message)[:90] for x in w]}", flush=True)
