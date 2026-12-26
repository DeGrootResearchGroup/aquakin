"""In-place edits between solves vs a fresh plant built that way; and windows."""
from common import *
from aquakin.plant import RecordedSignal, SignalRecord
import copy
m = model()
def build(**o):
    g = dict(sp=5., law="clip(5*([A]-a0),0,40)", a0=2., rec=[4., 9., 6.], uq="150+50*step(t-t1)", t1=1.3, V=300., A=100., sig="qir", feedQ="300+100*sin(2*pi*t)", cap=.95, kd=1.); g.update(o)
    p = Plant("p", time_unit="d")
    p.add_unit(MixerUnit("mix", ["f", "ras", "ir"], m))
    p.add_unit(cstr("t1", m, g["V"])); p.add_unit(cstr("t2", m, 500.))
    p.add_unit(DosingUnit("dose", Reagent.from_species(m, D=1000., S=50.), flow_signal="qd", gain=g["kd"]))
    p.add_unit(SetpointSplitter("sp", m, {}, remainder_port="cl", flow_signals={"ir": g["sig"]}))
    p.add_unit(IdealClarifier("clar", m, underflow_Q=g["uq"], constants={"t1": g["t1"]}, particulate_species=["B"], capture_efficiency=g["cap"]))
    p.add_unit(SetpointSplitter("sl", m, {}, remainder_port="ras", flow_signals={"was": "qw"}))
    p.add_unit(ExpressionController("cd", model=m, signal_name="qd", law=g["law"], constants={"a0": g["a0"]}))
    p.add_unit(ExpressionController("alt", signal_name="qir2", law="100+50*step(t-0.4)"))
    p.add_unit(PIController("pi", m, "A", setpoint=g["sp"], Kp=-30., Ti=.5, Tt=.2, offset=200., out_min=0., out_max=900., signal_name="qir"))
    p.add_unit(RecordedSignal("rs", signal_name="qw", record=SignalRecord([0., .5, 2.], g["rec"])))
    p.add_influent("feed", aquakin.plant.influent.InfluentExpression(m, Q=g["feedQ"], composition={"A": g["A"], "S": 10.}), to="mix.f")
    for a, b in [("mix","t1"),("t1","t2"),("t2","dose"),("dose","sp"),("sp.ir","mix.ir"),("sp.cl","clar"),("clar.underflow","sl"),("sl.ras","mix.ras"),("t2","cd.measured"),("t2","pi.measured")]: p.connect(a, b)
    return p
te = jnp.linspace(0., 2., 21)
def run(p, **k): return np.asarray(p.solve(t_span=(0., 2.), t_eval=te, rtol=1e-8, **k).state)
def eff(p):
    s = p.solve(t_span=(0., 2.), t_eval=te, rtol=1e-8); o = p.stream(s, "clar.overflow"); w = p.stream(s, "sl.was")
    return np.concatenate([np.asarray(s.state), np.asarray(o.Q)[:, None], np.asarray(o.C), np.asarray(w.Q)[:, None]], 1), s
base = build(); b0, sol0 = eff(base)
def setin(o, a, v): setattr(o, a, v)
E = {
 "pi.setpoint": (dict(sp=12.), lambda p: setin(p.units["pi"], "setpoint", 12.)),
 "law": (dict(law="clip(9*([A]-a0),0,30)"), lambda p: setin(p.units["cd"], "law", "clip(9*([A]-a0),0,30)")),
 "law const": (dict(a0=6.), lambda p: p.units["cd"].constants.__setitem__("a0", 6.)),
 "record": (dict(rec=[1., 2., 30.]), lambda p: setin(p.units["rs"], "record", SignalRecord([0., .5, 2.], [1., 2., 30.]))),
 "step const": (dict(t1=.3), lambda p: p.units["clar"].constants.__setitem__("t1", .3)),
 "underflow": (dict(uq="120+50*step(t-t1)"), lambda p: setin(p.units["clar"], "underflow_Q", "120+50*step(t-t1)")),
 "V": (dict(V=600.), lambda p: setin(p.units["t1"], "volume", 600.)),
 "infl comp": (dict(A=50.), lambda p: p.influents["feed"].composition.__setitem__("A", 50.)),
 "infl Q": (dict(feedQ="500+100*sin(2*pi*t)"), lambda p: setin(p.influents["feed"], "Q", "500+100*sin(2*pi*t)")),
 "signal name": (dict(sig="qir2"), lambda p: p.units["sp"].flow_signals.__setitem__("ir", "qir2")),
 "capture": (dict(cap=.5), lambda p: setin(p.units["clar"], "capture_efficiency", .5)),
 "gain": (dict(kd=3.), lambda p: setin(p.units["dose"], "gain", 3.)),
}
p = base
for n, (o, f) in E.items():
    p = build(); r, s = eff(p); f(p); g, _ = eff(p); fr, _ = eff(build(**o))
    ov = np.asarray(p.stream(s, "clar.overflow").C)  # old solution read after the edit
    print(f"{n:12s} edited-vs-fresh {abs(g-fr).max():.1e}  effect {abs(fr-b0).max():.1e}  old solution after edit {abs(ov-b0[:, -6+1:-1]).max():.1e}")
# windows
p = build(); s1 = p.solve(t_span=(0., .77), rtol=1e-8); s2 = p.solve(t_span=(.77, 2.), y0=s1.state[-1], t_eval=te[8:], rtol=1e-8)
print("windowed vs whole", abs(np.asarray(s2.state)-b0[8:, :s2.state.shape[1]]).max())
# params override by name vs built
P = p.parameter_values({"pi.setpoint": 12., "cd.a0": 6., "clar.t1": .3}); q = build(sp=12., a0=6., t1=.3)
sp_ = p.solve(t_span=(0., 2.), t_eval=te, params=P, rtol=1e-8); fr, sf = eff(q)
print("params override vs built", abs(np.asarray(sp_.state)-np.asarray(sf.state)).max(), abs(np.asarray(p.stream(sp_, "clar.overflow").C)-np.asarray(q.stream(sf, "clar.overflow").C)).max(), abs(np.asarray(p.stream(sp_, "clar.overflow").Q)-np.asarray(q.stream(sf, "clar.overflow").Q)).max())
