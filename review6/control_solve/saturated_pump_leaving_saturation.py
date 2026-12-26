"""#1921 item 2: a pump round a mixer and a splitter (no tank in the loop), its controller saturated at 0 at
the start and at the guard's probes, then opening to 0..300. The loop passes its feed on unchanged,
so RIGHT is the same tank fed directly (closed form of the loop: identity)."""
from common import *
from aquakin.plant.influent import InfluentSeries
m = model()
def build(loop, tol=1e-8):
    p = Plant("p", time_unit="d", recycle_tol=tol); p.add_unit(MixerUnit("mix", ["f", "w"] + (["b"] if loop else []), m)); p.add_unit(cstr("t", m, 5.))
    if loop:
        p.add_unit(SetpointSplitter("s", m, {}, remainder_port="o", flow_signals={"b": "q"})); p.add_unit(ExpressionController("c", model=m, signal_name="q", law="clip(1000*([B]-5000),0,300) + 200*step([S]-1.5)")); p.connect("t", "c.measured")
        p.connect("mix", "s"); p.connect("s.b", "mix.b"); p.connect("s.o", "t")
    else: p.connect("mix", "t")
    p.add_influent("f", InfluentSeries.constant(m, {"A": 50.}, Q=10.), to="mix.f"); p.add_influent("w", InfluentSeries.constant(m, {"S": 5.}, Q=10.), to="mix.w"); return p
te = jnp.linspace(0, 2., 9); R = np.asarray(build(False).solve((0., 2.), t_eval=te, rtol=1e-8).state)
for tol in (1e-8, None):
    p = build(True, tol); s = p.solve((0., 2.), t_eval=te, rtol=1e-8); print("tol", tol, "verdict M constant:", p._recycle._recycle_map_constant, "GOT-RIGHT", abs(np.asarray(s.state)[:, :4]-R).max(), "pump", [round(float(p.signals_at(t, y)["q"])) for t, y in zip(te, s.state)])
