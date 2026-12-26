"""Sensitivities through controlled recycles vs FD: steady (fwd, rev), dynamic (fwd, rev), by setpoint, law constant, flow, capture, k, split ratio."""
from common import *
from aquakin.plant.influent import InfluentSeries
m = model()
def build(tol=1e-8, free=True, stateless=False):
    p = Plant("p", time_unit="d", recycle_tol=tol)
    p.add_unit(MixerUnit("mix", ["f", "ras", "ir"], m)); p.add_unit(cstr("t1", m, 900.)); p.add_unit(cstr("t2", m, 1500.))
    p.add_unit(IdealClarifier("clar", m, underflow_Q=200., particulate_species=["B"], capture_efficiency=.95))
    if stateless:
        p.add_unit(RatioSplitter("rs", m, {"back": .5, "on": .5})); p.connect("mix", "rs"); p.connect("rs.on", "t1"); p.add_unit(MixerUnit("m0", ["f", "b"], m)); p.connect("m0", "mix.f"); p.connect("rs.back", "m0.b"); fin = "m0.f"
        p.add_unit(SetpointSplitter("sp", m, {"ir": 400.}, remainder_port="cl")); p.connect("t2", "sp"); p.add_unit(SetpointSplitter("sl", m, {"was": 10.}, remainder_port="ras"))
    else:
        p.connect("mix", "t1"); fin = "mix.f"
        p.add_unit(DosingUnit("dose", Reagent.from_species(m, D=1000., S=50.), flow_signal="qd")); p.connect("t2", "dose")
        p.add_unit(SetpointSplitter("sp", m, {}, remainder_port="cl", flow_signals={"ir": "qir"})); p.connect("dose", "sp")
        p.add_unit(SetpointSplitter("sl", m, {}, remainder_port="ras", flow_signals={"was": "qw"}))
        p.add_unit(ExpressionController("cd", model=m, signal_name="qd", law="clip(2*([A]+a0),0,40)", constants={"a0": 2.0})); p.connect("t2", "cd.measured")
        p.add_unit(PIController("pi", m, "A", signal_name="qir", setpoint=6. if free else 60., Kp=-30., Ti=1., Tt=.5, offset=200., out_min=0., out_max=1e5)); p.connect("t2", "pi.measured")
        p.add_unit(ExpressionController("cw", signal_name="qw", law="g*qir + 4", constants={"g": .02}))
    p.add_influent("feed", InfluentSeries.constant(m, {"A": 100., "S": 10.}, Q=300.), to=fin)
    for a, b in [("t1","t2"),("sp.ir","mix.ir"),("sp.cl","clar"),("clar.underflow","sl"),("sl.ras","mix.ras")]: p.connect(a, b)
    return p
def rows(p, names):
    P0 = p.default_parameters(); y0 = p.initial_state()
    out = lambda y: y[:8]
    ss = p.steady_state(); print("  steady conv", ss.converged, "qir", p.signals_at(0., ss.state).get("qir"), np.round(np.asarray(ss.state[:8]), 3))
    def fd(f):
        c = []
        for n in names:
            k = p.parameter_index(n); h = 1e-4*max(abs(float(P0[k])), 1e-3); c.append((np.asarray(f(P0.at[k].add(h)))-np.asarray(f(P0.at[k].add(-h))))/(2*h))
        return np.stack(c, 1)
    rel = lambda a, b: np.max(abs(np.asarray(a)-b), 0)/np.max(abs(b), 0)
    F = fd(lambda q: p.steady_state(q, y0=ss.state, tol=1e-11).state[:8])
    for md in ("forward", "reverse"): print("  steady", md, dict(zip(names, np.round(rel(p.steady_state_sensitivity(output_fn=lambda y, *a: y[:8], wrt=names, mode=md), F), 6))))
    G = fd(lambda q: p.solve((0., 3.), params=q, rtol=1e-10).state[-1][:8])
    for md in ("forward", "reverse"): print("  dynamic", md, dict(zip(names, np.round(rel(p.dynamic_sensitivity(output_fn=lambda s: s.state[-1][:8], t_span=(0., 3.), wrt=names, mode=md, rtol=1e-8), G), 6))), flush=True)
if __name__ == "__main__":
    ctl = ["pi.setpoint", "pi.Kp", "cd.a0", "cw.g", "clar.underflow_Q", "clar.capture_efficiency", "ab.r.k"]
    for lab, kw, nm in (("PI free", {}, ctl), ("PI sat", dict(free=False), ctl), ("stateless tol", dict(stateless=True), ["rs.back", "sp.ir", "sl.was", "clar.underflow_Q", "ab.r.k"]), ("stateless none", dict(stateless=True, tol=None), ["rs.back", "sp.ir", "sl.was", "clar.underflow_Q", "ab.r.k"])):
        print(lab)
        try: rows(build(**kw), nm)
        except Exception as e: print("  ERR", type(e).__name__, str(e)[:300])
