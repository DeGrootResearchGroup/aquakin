"""Nested stateless recycles, thickener/storage/delay in loops, starved pumps; audit by hand."""
from common import *
from aquakin.plant import *
from aquakin.plant.influent import InfluentExpression, InfluentSeries
m = model(); 
def storage_check(p, sol, n, st):
    u = p.units[n]; i = p._state_layout[n][0]; V = np.asarray(sol.state[:, i+4]); t = np.asarray(sol.t)
    src = [(c.from_unit, c.from_port) for c in p.connections if c.to_unit == n]
    Qi = sum(st[k][0] for k in src); Qo = st[(n, "out")][0]+st[(n, "bypass")][0]
    from scipy.integrate import trapezoid
    M = V[:, None]*np.asarray(sol.state[:, i:i+4]); net = sum(st[k][0][:, None]*st[k][1] for k in src)-sum(st[(n, q)][0][:, None]*st[(n, q)][1] for q in ("out", "bypass"))
    print("  storage dV", V[-1]-V[0], "RIGHT", trapezoid(Qi-Qo, t), " dM(S)", M[-1, 2]-M[0, 2], "RIGHT", trapezoid(net[:, 2], t), "V range", V.min(), V.max())
def A(tol):
    p = Plant("a", time_unit="d", recycle_tol=tol)
    p.add_unit(MixerUnit("m1", ["f", "r1", "r3"], m)); p.add_unit(MixerUnit("m2", ["a", "r2"], m))
    p.add_unit(RatioSplitter("s2", m, {"r2": .6, "o": .4})); p.add_unit(DosingUnit("dose", Reagent.from_species(m, D=500.), flow_signal="qd"))
    p.add_unit(SetpointSplitter("s1", m, {}, remainder_port="o", flow_signals={"r1": "qp"}))
    p.add_unit(cstr("t", m, 50.)); p.add_unit(ThresholdSplitter("th", m, threshold=250., threshold_port="hi", remainder_port="lo"))
    p.add_unit(ExpressionController("c", model=m, signal_name="qd", law="clip(3*[A],0,60)")); p.add_unit(ExpressionController("c2", signal_name="qp", law="clip(200*sin(2*pi*t)+20*qd,0,2000)"))
    p.add_influent("f", InfluentExpression(m, Q="200+180*sin(2*pi*t)", composition={"A": "50+20*cos(5*t)", "S": 10.}), to="m1.f")
    p.add_unit(RatioSplitter("s3", m, {"r3": .5, "o": .5}))
    for a, b in [("m1","m2"),("m2","dose"),("dose","s2"),("s2.r2","m2.r2") ,("s2.o","s1"),("s1.r1","m1.r1"),("s1.o","t"),("t","th"),("t","c.measured"),("th.hi","s3"),("s3.r3","m1.r3")]:
        p.connect(a, "m2.a" if (a, b) == ("m1", "m2") else b)
    return p
def B(tol):  # storage tank on a pump-round with thickener + starved pump
    p = Plant("b", time_unit="d", recycle_tol=tol)
    p.add_unit(MixerUnit("m1", ["f", "rej", "ras"], m)); p.add_unit(cstr("t", m, 100.))
    p.add_unit(IdealClarifier("cl", m, underflow_Q="120+100*sin(2*pi*t)", particulate_species=["B"], capture_efficiency=.9))
    p.add_unit(SetpointSplitter("sl", m, {"was": 60.}, remainder_port="o", flow_signals={"ras": "qr"}))
    p.add_unit(ExpressionController("c", model=m, signal_name="qr", law="4*[A]+60*step(t-0.9)"))
    p.add_unit(StorageTank("st", m, volume=20., output_flow=35., initial_fraction=.5)); p.add_unit(MixerUnit("m3", ["a", "b", "o"], m)); p.add_unit(HydraulicDelayUnit("dl", m, tau=.05, initial_flow=100.))
    p.add_influent("f", InfluentSeries(model=m, t=jnp.array([0., .5, .5001, 1., 1.5]), Q=jnp.array([200., 100., 300., 5., 220.]), C=jnp.tile(jnp.array([50., 0., 10., 0.]), (5, 1))), to="m1.f")
    for a, b in [("m1","t"),("t","cl"),("t","c.measured"),("cl.underflow","sl"),("sl.ras","m1.ras"),("sl.was","st"),("st.out","m3.a"),("st.bypass","m3.b"),("sl.o","m3.o"),("m3","dl"),("dl","m1.rej")]: p.connect(a, b)
    return p
if __name__ == "__main__":
  for nm, f in (("B", B),):
    r = {}
    for tol in (1e-8, None):
        p = f(tol)
        try:
            s = p.solve((0., 1.5), t_eval=jnp.linspace(0., 1.5, 3001), rtol=1e-8); print(nm, tol); st, sig = audit(p, s); r[tol] = np.asarray(s.state)
            if nm == "B": storage_check(p, s, "st", st)
        except Exception as e: print(nm, tol, "ERR", type(e).__name__, str(e)[:300])
    if len(r) == 2: print("   tol vs none", abs(r[1e-8]-r[None]).max())
