"""F2 on ordinary >= 50-state plants, all options left at the default. argv[1] picks the plant.
RIGHT: central differences of a tight forward solve (two steps); second route, dynamic_sensitivity(mode='forward').
GOT: reverse dynamic_sensitivity, jax.grad through solve; PATCHED: the pair test replaced by reachability along streams.
ir      ASM1, 5 tanks + ideal clarifier + holding tank... (see each builder)"""
from rc import *
from aquakin.plant import colored
import time
m = aquakin.load_model("asm1"); X = ["XI", "XS", "XB_H", "XB_A", "XP", "XND"]
feed = {"SI": 30., "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17, "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.}
def tank(n, V, kla, ports=("in",)): return CSTRUnit(n, m, volume=V, input_port_names=list(ports), conditions={"T": 288.15}, aeration=Aeration(kla=kla) if kla else None)
def was_digester(law="300*step(t-2)"):
    """3 tanks, clarifier, RAS; wastage pumped to an aerobic digester from day 2: 4 tanks + thickened-sludge store."""
    p = Plant("p", time_unit="d"); p.add_unit(MixerUnit("mix", ["f", "ras"], m))
    for i, k in ((1, 0), (2, 200.), (3, 200.)): p.add_unit(tank(f"t{i}", 1300., k))
    p.add_unit(IdealClarifier("clar", m, underflow_Q=9300.)); p.add_unit(SetpointSplitter("sl", m, {"was": law}, remainder_port="ras"))
    p.add_unit(StorageTank("store", m, volume=3000., output_flow=100., initial_fraction=.5))
    p.add_influent("feed", m.influent(feed, Q=9223.), to="mix.f")
    for a, b in [("mix","t1"),("t1","t2"),("t2","t3"),("t3","clar"),("clar.underflow","sl"),("sl.ras","mix.ras"),("sl.was","store")]: p.connect(a, b)
    return p, ("store", "XB_H")
def bypass_ir(law="20000*step(t-1)"):
    """4 tanks and a Takacs clarifier; the internal recycle is started on day 1."""
    p = Plant("p", time_unit="d"); p.add_unit(MixerUnit("mix", ["f", "ras", "ir"], m))
    for i, k in ((1, 0), (2, 0), (3, 200.), (4, 200.)): p.add_unit(tank(f"t{i}", 1300., k))
    p.add_unit(SetpointSplitter("sp", m, {"ir": law}, remainder_port="cl")); p.add_unit(TakacsClarifier("clar", m, 1500., 4., underflow_Q=9300.) if False else IdealClarifier("clar", m, underflow_Q=9300.))
    p.add_unit(SetpointSplitter("sl", m, {"was": 200.}, remainder_port="ras"))
    p.add_influent("feed", m.influent(feed, Q=9223.), to="mix.f")
    for a, b in [("mix","t1"),("t1","t2"),("t2","t3"),("t3","t4"),("t4","sp"),("sp.ir","mix.ir"),("sp.cl","clar"),("clar.underflow","sl"),("sl.ras","mix.ras")]: p.connect(a, b)
    return p, ("t1", "SNO")
def ir_takacs(law="20000*step(t-1)"):
    """BSM1 layout with 3 tanks and its ten-layer Takacs clarifier; the internal recycle pump is started on day 1."""
    p = Plant("p", time_unit="d"); p.add_unit(MixerUnit("mix", ["f", "ras", "ir"], m))
    for i, k in ((1, 0), (2, 200.), (3, 200.)): p.add_unit(tank(f"t{i}", 1500., k))
    p.add_unit(SetpointSplitter("sp", m, {"ir": law}, remainder_port="cl")); p.add_unit(TakacsClarifier("clar", m, 750., 4., underflow_Q=9300., particulate_species=X))
    p.add_unit(SetpointSplitter("sl", m, {"was": 200.}, remainder_port="ras"))
    p.add_influent("feed", m.influent(feed, Q=9223.), to="mix.f")
    for a, b in [("mix","t1"),("t1","t2"),("t2","t3"),("t3","sp"),("sp.ir","mix.ir"),("sp.cl","clar"),("clar.underflow","sl"),("sl.ras","mix.ras")]: p.connect(a, b)
    return p, ("t1", "SNO")
def dose_later():
    p, o = bypass_ir("20000"); p2 = Plant("p", time_unit="d"); p2.add_unit(DosingUnit("c", Reagent.from_species(m, SS=4e5), flow_signal="q")); p2.add_unit(ExpressionController("law", signal_name="q", law="2*step(t-1)")); p2.add_unit(MixerUnit("mix", ["f", "ras"], m))
    for i, k in ((1, 0), (2, 0), (3, 200.), (4, 200.)): p2.add_unit(tank(f"t{i}", 1300., k))
    p2.add_unit(IdealClarifier("clar", m, underflow_Q=9300.)); p2.add_unit(SetpointSplitter("sl", m, {"was": 200.}, remainder_port="ras"))
    p2.add_influent("feed", m.influent(feed, Q=9223.), to="mix.f")
    for a, b in [("mix","c"),("c","t1"),("t1","t2"),("t2","t3"),("t3","t4"),("t4","clar"),("clar.underflow","sl"),("sl.ras","mix.ras")]: p2.connect(a, b)
    return p2, ("t1", "SNO")
def sbr():
    """An SBR, then an effluent equalization tank and two polishing tanks (the SBR decants on schedule)."""
    from aquakin.plant import SBRUnit, SBRPhase, InterfaceSettling
    ph = [SBRPhase("fill", .05, feed=True), SBRPhase("react", .13, kla=240.), SBRPhase("settle", .04, settle=True), SBRPhase("decant", .03, decant=True)]
    p = Plant("p", time_unit="d"); p.add_unit(SBRUnit("sbr", m, ph, full_volume=1000., feed_flow=5000., decant_flow=8000., settling=InterfaceSettling(v_settle=400., area=200.), particulate_species=X, initial_fraction=.5, conditions={"T": 293.15}, feed="batch"))
    p.add_unit(StorageTank("eq", m, volume=1500., output_flow=900., initial_fraction=.5))
    for n in ("pol1", "pol2"): p.add_unit(tank(n, 300., 100.))
    p.add_influent("feed", m.influent(feed, Q=5000.), to="sbr.feed")
    p.connect("sbr.effluent", "eq"); p.connect("eq.out", "pol1"); p.connect("pol1", "pol2"); return p, ("eq", "SNO")
def level():
    """Level-controlled equalization tank ahead of 4 tanks: outflow clip(bias+gain*(V-Vset),0,max) is 0 until the tank fills."""
    p = Plant("p", time_unit="d"); p.add_unit(StorageTank("eq", m, volume=4000., level_setpoint=2000., level_gain=30., output_flow_max=20000., initial_fraction=.2))
    for i, k in ((1, 0), (2, 0), (3, 200.), (4, 200.)): p.add_unit(tank(f"t{i}", 1300., k))
    p.add_influent("feed", m.influent(feed, Q=9223.), to="eq")
    for a, b in [("eq.out","t1"),("t1","t2"),("t2","t3"),("t3","t4")]: p.connect(a, b)
    return p, ("t1", "SS")
def reach(self, coupling_mask=None, _orig=colored.ColoredJacobianManager._structural_plant_pattern):
    return _orig(self, coupling_mask=None)
if __name__ == "__main__":
    name = sys.argv[1]; T = float(sys.argv[2]) if len(sys.argv) > 2 else 5.
    p, (u, sp) = globals()[name](); p.initial_state(); n = p.initial_state().size
    names = [(a, e) for a, es in p.state_names().items() for e in es]; i = names.index((u, sp))
    par = [q for q in p.parameter_names() if q.endswith(".bH") or q.endswith("muH")][:2]; P0 = p.default_parameters(); idx = [p.parameter_index(q) for q in par]
    kw = dict(output_fn=lambda s: s.state[-1][i:i+1], t_span=(0., T), wrt=par)
    print(name, "states", n, "output", (u, sp), "wrt", par, flush=True)
    for h in (1e-2, 3e-3):
        print("RIGHT fd", h, [float((p.solve(t_span=(0., T), params=P0.at[k].multiply(1+h), rtol=1e-8).state[-1][i]-p.solve(t_span=(0., T), params=P0.at[k].multiply(1-h), rtol=1e-8).state[-1][i])/(2*h*P0[k])) for k in idx], flush=True)
    def go(lab, f):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: v = np.asarray(f()).ravel()
            except Exception as e: v = f"{type(e).__name__} {str(e)[:200]}"
        print(f"{lab:26s}", v, "warn", [str(x.message)[:120] for x in w], flush=True)
    go("GOT reverse default", lambda: p.dynamic_sensitivity(**kw))
    go("forward", lambda: p.dynamic_sensitivity(mode="forward", **kw))
    go("reverse dense", lambda: p.dynamic_sensitivity(integrator=IntegratorConfig(colored_jacobian=False), **kw))
    colored.ColoredJacobianManager._structural_plant_pattern = reach
    q, _ = globals()[name](); q.initial_state(); go("PATCHED no probe mask", lambda: q.dynamic_sensitivity(**kw))
    for z, l in ((p, "as is"), (q, "patched")):
        b = z._colored._adjoint_builder; print("colours", l, None if b is None else (b[1], b[2]))
