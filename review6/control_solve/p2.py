"""steady state (ptc, coloured ptc, forward) against a 400 d dynamic solve, control variants."""
from common import *
m = model()
def build(pi=None, law="clip(5*([A]-a0),0,40)", rtot=None, feedQ=300., aw=True, sensor=False, extra=0.):
    p = Plant("p", time_unit="d")
    p.add_unit(MixerUnit("mix", ["f", "ras", "ir"], m))
    p.add_unit(cstr("t1", m, 300.)); p.add_unit(cstr("t2", m, 500.))
    p.add_unit(DosingUnit("dose", Reagent.from_species(m, D=1000., S=50.), flow_signal="qd"))
    p.add_unit(SetpointSplitter("sp", m, {}, remainder_port="cl", flow_signals={"ir": "qir"}))
    p.add_unit(IdealClarifier("clar", m, underflow_Q=200., particulate_species=["B"], capture_efficiency=.95))
    p.add_unit(SetpointSplitter("sl", m, {}, remainder_port="ras", flow_signals={"was": "qw"}))
    p.add_unit(ExpressionController("cd", model=m, signal_name="qd", law=law, constants={"a0": 2.0} if "a0" in law else {}))
    pi = pi or dict(setpoint=6., Kp=-300., Ti=.1, Tt=.05, offset=200., out_min=0., out_max=900.)
    if sensor:
        p.add_unit(Sensor("se", model=m, measured="A", signal_name="Am", tau=0.05, order=2)); p.connect("dose", "se.measured")
        p.add_unit(PIController("pi", None, None, measured_signal="Am", signal_name="qir", use_antiwindup=aw, **pi))
    else:
        p.add_unit(PIController("pi", m, "A", signal_name="qir", use_antiwindup=aw, **pi)); p.connect("t2", "pi.measured")
    p.add_unit(ExpressionController("cw", signal_name="qw", law="0.02*qir + 4"))
    p.add_influent("feed", aquakin.plant.influent.InfluentSeries.constant(m, {"A": 100., "S": 10.}, Q=feedQ), to="mix.f")
    for a, b in [("mix","t1"),("t1","t2"),("t2","dose"),("dose","sp"),("sp.ir","mix.ir"),("sp.cl","clar"),("clar.underflow","sl"),("sl.ras","mix.ras"),("t2","cd.measured")]: p.connect(a, b)
    return p
P = lambda **k: {**dict(setpoint=6., Kp=-300., Ti=.1, Tt=.05, offset=200., out_min=0., out_max=900.), **k}
cases = {"PI free": {}, "PI sensor": dict(sensor=True), "PI sat hi": dict(pi=P(setpoint=.5)), "PI sat lo": dict(pi=P(setpoint=60.)), "no antiwindup, sat": dict(pi=P(setpoint=60.), aw=False),
 "no antiwindup, free": dict(aw=False), "dose const law": dict(law="7.5")}
for n, kw in cases.items():
    try:
        p = build(**kw); d = p.solve(t_span=(0., 400.), t_eval=jnp.array([399., 400.]), rtol=1e-7); y = np.asarray(d.state[-1])
        print(n, "| dyn: q", {k: round(float(v), 4) for k, v in p.signals_at(400., y).items()}, "drift/d", f"{abs(d.state[-1]-d.state[0]).max():.1e}")
        for lab, f in (("ptc", lambda: p.steady_state()), ("ptc col", lambda: p.steady_state(colored_jacobian=True)), ("fwd", lambda: p.run_to_steady_state())):
            r = f(); e = abs(np.asarray(r.state)-y)/(abs(y)+1e-3)
            print(f"    {lab:8s} conv {r.converged} {r.method} max rel diff {e.max():.1e} at {p._describe_state_index(int(e.argmax()))}")
    except Exception as ex: print(n, "ERR", type(ex).__name__, str(ex)[:300])
