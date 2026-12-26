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
