"""F2, switch late (after the probe's reach in time). argv: plant start T. Plants: ir_takacs, sbr_ot, was_digester (store), hours: ir_takacs on an hour clock."""
from rc import *
import f2_natural as F
from aquakin.plant import colored, SBRUnit, SBRPhase, InterfaceSettling
m = F.m
def sbr_ot(st):
    """An SBR with a long first cycle: decants on day `st` into a polishing line that also takes a side stream."""
    ph = [SBRPhase("react", st-.2, kla=240.), SBRPhase("settle", .1, settle=True), SBRPhase("decant", .1, decant=True)]
    p = Plant("p", time_unit="d"); p.add_unit(SBRUnit("sbr", m, ph, full_volume=1000., feed_flow=None, decant_flow=5000., settling=InterfaceSettling(v_settle=400., area=200.), particulate_species=F.X, initial_fraction=.5, conditions={"T": 293.15}, feed="continuous"))
    p.add_influent("feed", m.influent(F.feed, Q=10.), to="sbr.feed")
    for i, n in enumerate(("pol1", "pol2", "pol3")): p.add_unit(F.tank(n, 300., 100., ("in", "side") if i == 0 else ("in",)))
    p.add_influent("side", m.influent(F.feed, Q=200.), to="pol1.side")
    p.connect("sbr.effluent", "pol1.in"); p.connect("pol1", "pol2"); p.connect("pol2", "pol3"); return p, ("pol1", "SNO")
def late_ir(st): return F.ir_takacs(f"20000*step(t-{st})")
def late_store(st): return F.was_digester(f"300*step(t-{st})")
a, st, T = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); mk = lambda: globals()[a](st)
p, (u, sp) = mk(); y = p.initial_state(); i = p._state_layout[u][0]+m.species_index[sp]; q = "asm1.bH"; q = [n for n in p.parameter_names() if n.endswith("bH")][0]; k = p.parameter_index(q); P0 = p.default_parameters()
kw = dict(output_fn=lambda s: s.state[-1][i:i+1], t_span=(0., T), wrt=[q])
def go(lab, f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: v = f()
        except Exception as e: v = f"{type(e).__name__} {str(e)[:200]}"
    print(f"{lab:24s}", v, [str(x.message)[:110] for x in w], flush=True)
print(a, "states", y.size, "switch", st, "end", T, "output", u, sp)
fd = lambda h: (float(p.solve(t_span=(0., T), params=P0.at[k].multiply(1+h), rtol=1e-8).state[-1][i])-float(p.solve(t_span=(0., T), params=P0.at[k].multiply(1-h), rtol=1e-8).state[-1][i]))/(2*h*float(P0[k]))
go("RIGHT fd", lambda: [fd(1e-2), fd(3e-3)])
go("GOT reverse default", lambda: float(p.dynamic_sensitivity(**kw)[0, 0]))
go("forward", lambda: float(p.dynamic_sensitivity(mode="forward", **kw)[0, 0]))
colored.ColoredJacobianManager._structural_plant_pattern = F.reach
z, _ = mk(); z.initial_state(); go("PATCHED no probe mask", lambda: float(z.dynamic_sensitivity(**kw)[0, 0]))
