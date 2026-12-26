"""An MBR whose drawn sludge is recirculated (the usual anoxic-tank + MBR layout).

Feed Q=100 -> anoxic -> MBR; the MBR's sludge draw (its waste_flow: 4 Q = 400 recirculated + 5 wasted) goes
to a splitter that wastes 5 and returns the rest.
RIGHT (by hand, constant volumes): sludge draw 405, recirculation 400, MBR inflow 500, permeate 95, waste 5;
the tracer S leaves at the feed's 10 g/m3; A in the tanks from the two linear balances with k=2/d.
GOT: what the plant gives (default settings)."""
from common import *
m = model(); Q, W, w, V1, V2, k = 100., 405., 5., 50., 100., 2.
def build(W=W, tol=1e-8, **kw):
    p = Plant("p", time_unit="d", recycle_tol=tol, **kw); p.add_unit(cstr("anoxic", m, V1, ("f", "r")))
    p.add_unit(MBRUnit("mbr", m, volume=V2, waste_flow=W, membrane_area=500., rejected_species=["B"] if "rejected_species" in MBRUnit.__dataclass_fields__ else None, conditions={"T": 293.15}) if "rejected_species" in MBRUnit.__dataclass_fields__ else
               MBRUnit("mbr", m, volume=V2, waste_flow=W, membrane_area=500., particulate_species=["B"], conditions={"T": 293.15}))
    p.add_unit(SetpointSplitter("sl", m, {"was": w}, remainder_port="ras"))
    p.add_influent("feed", aquakin.plant.influent.InfluentSeries.constant(m, {"A": 100., "S": 10.}, Q=Q), to="anoxic.f")
    p.connect("anoxic", "mbr"); p.connect("mbr.waste", "sl"); p.connect("sl.ras", "anoxic.r"); return p
R = W-w; M = np.array([[-(Q+R)-k*V1, R], [Q+R, -(Q+R)-k*V2]]); A = np.linalg.solve(M, [-Q*100., 0.])
print("RIGHT flows ras", R, "permeate", Q-w, "was", w, " A", A)
for kw in (dict(), dict(tol=None), dict(W=90.)):
    try:
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always"); p = build(**kw); s = p.solve((0., 60.)); r = p.steady_state()
        o = p.outputs_at(60., s.state[-1]); print(kw, "GOT", {f"{a}.{b}": round(float(v.Q), 4) for (a, b), v in o.items()}, "A", np.asarray(s.state[-1])[[0, 4]], "steady", np.asarray(r.state)[[0, 4]], r.converged, [str(x.message)[:200] for x in ws])
    except Exception as e: print(kw, "GOT", type(e).__name__, str(e)[:400])
