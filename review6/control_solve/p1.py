"""Combined plant: varying feed w/ step(), two controllers sharing one sensor, dose on law in recycle,
PI-driven internal recycle, signal-driven wastage, schedule RAS; balances by hand + integral balance."""
from common import *
m = model()
IX = m.species_index
def build(tol=1e-8, cap=None):
    kw = {} if cap is None else dict(recycle_max_passes=cap)
    p = Plant("p", time_unit="d", recycle_tol=tol, **kw)
    p.add_unit(MixerUnit("mix", ["f", "ras", "ir"], m))
    p.add_unit(cstr("t1", m, 100.)); p.add_unit(cstr("t2", m, 200.))
    p.add_unit(DosingUnit("dose", Reagent.from_species(m, D=1000., S=50.), flow_signal="qd"))
    p.add_unit(SetpointSplitter("sp", m, {}, remainder_port="cl", flow_signals={"ir": "qir"}))
    p.add_unit(IdealClarifier("clar", m, underflow_Q="150 + 50*step(t-1.3)", particulate_species=["B"], capture_efficiency=.95))
    p.add_unit(SetpointSplitter("sl", m, {}, remainder_port="ras", flow_signals={"was": "qw"}))
    p.add_unit(ExpressionController("cd", model=m, signal_name="qd", law="clip(5*([A]-a0)+3*step(t-0.7)*step(0.75-t),0,40)", constants={"a0": 2.0}))
    p.add_unit(PIController("pi", m, "A", setpoint=6., Kp=-300., Ti=.1, Tt=.05, offset=200., out_min=0., out_max=900., signal_name="qir"))
    p.add_unit(ExpressionController("cw", signal_name="qw", law="0.02*qir + 4*step(t-2)"))
    p.add_influent("feed", aquakin.plant.influent.InfluentExpression(m, Q="300 + 200*sin(2*pi*t) + 400*step(t-1.6)*step(1.65-t)", composition={"A": 100., "S": 10.}) , to="mix.f")
    for a, b in [("mix","t1"),("t1","t2"),("t2","dose"),("dose","sp"),("sp.ir","mix.ir"),("sp.cl","clar"),("clar.underflow","sl"),("sl.ras","mix.ras"),("t2","cd.measured"),("t2","pi.measured")]: p.connect(a, b)
    return p
if __name__ == "__main__":
    te = jnp.linspace(0., 3., 6001)
    ref = None
    for tol in (1e-8, None):
        p = build(tol); sol = p.solve(t_span=(0., 3.), t_eval=te, rtol=1e-8)
        st, sig = audit(p, sol)
        ts = np.asarray(sol.t); y = np.asarray(sol.state)
        V = {"t1": 100., "t2": 200.}
        inv = lambda sp: sum(V[u]*y[:, p._state_layout[u][0]+IX[sp]] for u in V)
        F = lambda k, sp: st[k][0]*st[k][1][:, IX[sp]]
        from scipy.integrate import trapezoid, cumulative_trapezoid
        qd = np.array([float(s["qd"]) for s in sig])
        for name, sps, src in (("A+B", ("A","B"), 0.), ("S", ("S",), 50.), ("D", ("D",), 1000.)):
            net = sum(F((None,"feed"),s)-F(("clar","overflow"),s)-F(("sl","was"),s) for s in sps)+qd*src
            I = trapezoid(net, ts); d = sum(inv(s)[-1]-inv(s)[0] for s in sps)
            print(f"  tol={tol} {name}: GOT inventory change {d:.5f}  RIGHT (integral of boundary) {I:.5f}")
        if ref is None: ref = y
        else: print("  max diff vs default", abs(ref-y).max())
        print("  qir range", min(float(s['qir']) for s in sig), max(float(s['qir']) for s in sig))
    for kw in (dict(integrator=aquakin.IntegratorConfig(colored_jacobian=True)), dict(integrator=aquakin.IntegratorConfig(colored_jacobian=False)), dict(forward_fast=True)):
        s2 = build().solve(t_span=(0.,3.), t_eval=te, rtol=1e-8, **kw); print(list(kw.values()), "max diff", abs(ref-np.asarray(s2.state)).max())
