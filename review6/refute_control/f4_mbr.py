"""F4 by a different route: integrate the two tanks and the pump rule q_waste=min(W, q_in) by hand (scipy), S tracer at the feed's."""
from rc import *
sys.path.insert(0, "/tmp/claude-0/s/258095737608/scratchpad/r6/control_solve"); 
from scipy.integrate import solve_ivp
m = aquakin.load_model("asm1"); Q, w = 1000., 20.; X = ["XI", "XS", "XB_H", "XB_A", "XP", "XND"]
def build(R, eq=False, **o):
    """Q=1000, R = internal sludge return to the anoxic tank; MBR draws R+w. eq: the return is pumped by a splitter, waste = remainder."""
    p = Plant("mbr", time_unit="d", **o); p.add_unit(CSTRUnit("anoxic", m, volume=300., input_port_names=["f", "r"], conditions={"T": 288.15}))
    p.add_unit(MBRUnit("mbr", m, volume=500., waste_flow=R+w, membrane_area=2000., particulate_species=X, aeration=Aeration(kla=240.), conditions={"T": 288.15}))
    p.add_unit(SetpointSplitter("sl", m, {"ras": R} if eq else {"was": w}, remainder_port="was" if eq else "ras"))
    p.add_influent("feed", m.influent({"SI": 30., "SS": 69.5, "XI": 51., "XS": 202., "XB_H": 28., "SNH": 31., "SALK": 7.}, Q=Q), to="anoxic.f")
    p.connect("anoxic", "mbr"); p.connect("mbr.waste", "sl"); p.connect("sl.ras", "anoxic.r"); return p
for R, eq in ((500., False), (979., False), (1500., False), (3000., False), (3000., True)):
    try:
        p = build(R, eq); s = p.solve((0., 1.)); o = p.outputs_at(1., s.state[-1])
        ti = lambda n: float(o[n].C[m.species_index["SI"]])
        print(f"R={R} splitter {'pumps the return' if eq else 'pumps the waste'}: RIGHT ras {R} was {w} permeate {Q-w} | GOT", {k[0]+"."+k[1]: round(float(v.Q), 3) for k, v in o.items()}, "SI", round(ti(("mbr", "permeate")), 3), flush=True)
    except Exception as e: print(f"R={R} {'pumps the return' if eq else 'pumps the waste'}", type(e).__name__, str(e)[:130], flush=True)
