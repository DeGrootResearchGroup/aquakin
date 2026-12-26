"""SBR (storage feed) in a plant with a signal-driven return and a law sensing it: conserved totals by integrating the boundary."""
from common import *
from aquakin.plant import SBRUnit, SBRPhase
from aquakin.plant.influent import InfluentExpression
from aquakin.plant import settling as st_
from scipy.integrate import trapezoid
m = model()
Ideal = st_.InterfaceSettling
p = Plant("p", time_unit="d")
p.add_unit(MixerUnit("mix", ["f", "r"], m)); p.add_unit(DosingUnit("d", Reagent.from_species(m, D=100.), flow_signal="qd"))
p.add_unit(SBRUnit("sbr", m, phases=[SBRPhase("fill", .1, feed=True), SBRPhase("react", .1), SBRPhase("settle", .05, settle=True), SBRPhase("decant", .05, decant=True)], full_volume=100., feed_flow=300., decant_flow=500., settling=Ideal(v_settle=60., area=25.), conditions={"T": 293.15}, particulate_species=["B"], feed="storage", storage_volume=60., initial_fraction=.4))
p.add_unit(cstr("pol", m, 30.)); p.add_unit(SetpointSplitter("s", m, {}, remainder_port="o", flow_signals={"r": "q"}))
p.add_unit(ExpressionController("c", model=m, signal_name="qd", law="clip(0.2*[A],0,5)+3*step(t-0.33)*step(0.36-t)")); p.add_unit(ExpressionController("c2", signal_name="q", law="8*qd"))
p.add_influent("f", InfluentExpression(m, Q="90+40*sin(2*pi*t)", composition={"A": 60., "S": 7.}), to="mix.f")
p.connect("mix", "d"); p.connect("d", "sbr"); p.connect("sbr.effluent", "pol"); p.connect("pol", "s"); p.connect("s.r", "mix.r"); p.connect("sbr.effluent", "c.measured")
s = p.solve((0., 1.2), t_eval=jnp.linspace(0, 1.2, 12001), rtol=1e-7); st, sig = audit(p, s)
nm = p.state_names()["sbr"]; print(nm); y = np.asarray(p.states_by_unit(s.state[0])["sbr"])
i0 = p._state_layout["sbr"][0]; Y = np.asarray(s.state); t = np.asarray(s.t); ip = p._state_layout["pol"][0]
def inv(j):
    names = list(nm); V = Y[:, i0+names.index("V")]; C = Y[:, i0+j]; sv = [k for k, n in enumerate(names) if "storage" in n.lower() and n.endswith("V")]; sc = [k for k, n in enumerate(names) if "storage" in n.lower() and n.endswith(m.species[j])]
    return V*C + Y[:, i0+sv[0]]*Y[:, i0+sc[0]] + 30.*Y[:, ip+j]
qd = np.array([float(g["qd"]) for g in sig]); F = lambda k, j: st[k][0]*st[k][1][:, j]
for lab, js, src in (("A+B", (0, 1), 0), ("S", (2,), 0), ("D", (3,), 100.)):
    net = sum(F((None, "f"), j)-F(("s", "o"), j)-F(("sbr", "overflow"), j) for j in js)+qd*src
    print(lab, "GOT", sum(inv(j)[-1]-inv(j)[0] for j in js), "RIGHT", trapezoid(net, t))
