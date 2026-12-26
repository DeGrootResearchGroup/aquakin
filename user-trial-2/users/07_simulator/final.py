"""35-day run of the 3-tank plant (Lucia).  python final.py [noiss] [bw]"""
import sys
import numpy as np, openpyxl, aquakin, jax.numpy as jnp
from aquakin.plant import InfluentSeries, SetpointSplitter, TakacsClarifier, derived_COD, derived_TKN

MG = 3785.411784; FT2 = 0.09290304; FT = 0.3048; LB = 0.45359237   # m3/MG, m2/ft2, m/ft, kg/lb
ISS = "noiss" not in sys.argv
model = aquakin.load_model_from_file("asm1_iss.yaml") if ISS else aquakin.load_model("asm1")
ix = model.species_index
iXB, iXP = 0.086, 0.06          # g N/g COD: asm1 defaults (model.summary())

# ---------------------------------------------------------------- influent
wb = openpyxl.load_workbook("influent_april.xlsx", data_only=True)
rows = np.array([r[1:] for r in wb["Influent"].iter_rows(min_row=2, values_only=True)], float)
Q, COD, TKN, TP, NO3, pH, ALK, XISS, TC = rows.T
f = {r[0]: r[1] for r in wb["Fractions"].iter_rows(min_row=2, values_only=True)}
s = {}
s["SS"] = f["Fbs"] * COD
s["SI"] = f["Fus"] * COD
s["XI"] = f["Fup"] * COD
s["XB_H"] = f["Fzbh"] * COD
s["XS"] = COD - s["SS"] - s["SI"] - s["XI"] - s["XB_H"]           # the remainder
s["SNH"] = f["Fna"] * TKN
orgN = TKN - s["SNH"]
partN = f["Fnox"] * orgN                                          # ALL particulate organic N
boundN = iXB * s["XB_H"] + iXP * s["XI"]                          # already inside XB_H and XI
s["XND"] = np.maximum(partN - boundN, 0.0)
s["SND"] = orgN - boundN - s["XND"]                               # closes TKN on every row
s["SNO"] = NO3
s["SALK"] = ALK                                                   # mmol/L = mol/m3
if ISS: s["XISS"] = XISS
C = np.zeros((len(Q), len(model.species)))
for k, v in s.items(): C[:, ix[k]] = v
print("COD back, max error:", float(np.abs(np.asarray(derived_COD(jnp.asarray(C), model)) - COD).max()),
      " TKN back, max error:", float(np.abs(np.asarray(derived_TKN(jnp.asarray(C), model)) - TKN).max()))
print("days with XND clipped:", np.where(partN < boundN)[0] + 1, "worst shift g N/m3", (boundN - partN).max())
print("day 1:", {k: round(float(v[0]), 3) for k, v in s.items()})
n = len(Q)
ts = np.repeat(np.arange(n + 1.0), 2)[1:-1]                       # 0,1,1,2,2,...,35: each day held
step = lambda a: np.repeat(a, 2, axis=0)
series = lambda t, q, c, T: InfluentSeries(t=jnp.asarray(t), Q=jnp.asarray(q), C=jnp.asarray(c), model=model, T=jnp.asarray(T))
feed = series(ts, step(Q) * MG, step(C), step(TC) + 273.15)
w = Q / Q.sum()
feed_mean = series([0.0, 1.0], np.full(2, Q.mean() * MG), np.tile(w @ C, (2, 1)), np.full(2, w @ TC + 273.15))

# ---------------------------------------------------------------- plant
V = {"tank1": 0.5 * MG, "tank2": 1.0 * MG, "tank3": 1.0 * MG}
part = ["XS", "XI", "XB_H", "XB_A", "XP", "XND"] + ["XISS"] * ISS
fac = dict(XS=.75, XI=.75, XB_H=.75, XB_A=.75, XP=.75, XND=0.0, **({"XISS": 1.0} if ISS else {}))
# default: package (BSM1) settling; "bw": double-exponential values I use in my simulator (from memory)
SET = {"v0": 410.0, "vmax": 270.0, "rh": 0.0004, "rp": 0.0025, "fns": 0.001, "X_threshold": 3000.0} if "bw" in sys.argv else None
def build(name, influent):
    p = aquakin.Plant(name, time_unit="d")
    air = aquakin.Aeration(do_setpoint=2.0)
    cond = {"T": 289.15}
    p.add_unit(aquakin.CSTRUnit("tank1", model, volume=V["tank1"], input_port_names=["feed", "ras", "nitrate"], conditions=cond))
    p.add_unit(aquakin.CSTRUnit("tank2", model, volume=V["tank2"], input_port_names=["in"], conditions=cond, aeration=air))
    p.add_unit(aquakin.CSTRUnit("tank3", model, volume=V["tank3"], input_port_names=["in"], conditions=cond, aeration=air))
    p.add_unit(SetpointSplitter("ir_split", model, {"nitrate": 12.6 * MG}, remainder_port="to_clarifier"))
    p.add_unit(TakacsClarifier("clarifier", model, area=9000 * FT2, height=13 * FT, underflow_Q=(4.2 + 0.06) * MG,
                               particulate_species=part, tss_factors=fac, **({"settling_params": SET} if SET else {})))
    p.add_unit(SetpointSplitter("was_split", model, {"was": 0.06 * MG}, remainder_port="ras"))
    p.add_influent("feed", influent, to="tank1.feed")
    for a, b in [("tank1", "tank2"), ("tank2", "tank3"), ("tank3", "ir_split"), ("ir_split.nitrate", "tank1.nitrate"),
                 ("ir_split.to_clarifier", "clarifier"), ("clarifier.underflow", "was_split"), ("was_split.ras", "tank1.ras")]:
        p.connect(a, b)
    p.effluent_endpoint = "clarifier.overflow"
    for a, b in [("effluent", "clarifier.overflow"), ("wastage", "was_split.was"), ("ras", "was_split.ras"),
                 ("internal_recycle", "ir_split.nitrate")]:
        p.register_stream(a, b)
    return p

def tss(st):
    c = np.asarray(st.C)
    return sum(fac[k] * c[:, ix[k]] for k in part)
tmean = lambda y, t: np.trapezoid(y, t) / (t[-1] - t[0])

if __name__ == "__main__":
    p0 = build("mean_load", feed_mean)
    print(p0.check().summary())
    ss = p0.steady_state()
    print("start: steady state at the mean load:", ss.converged, ss.method, ss.residual)
    for u in V: print(u, {k: round(v, 2) for k, v in p0.named_state(ss.state)[u].items()})
    p = build("april", feed)
    t = np.linspace(0, 35, 35 * 48 + 1)
    sol = p.solve(t_span=(0.0, 35.0), t_eval=jnp.asarray(t), y0=ss.state, forward_fast=True)
    np.savez("sol_%s%s.npz" % ("iss" if ISS else "noiss", "_bw" if SET else ""), t=t, state=np.asarray(sol.state))
    eff, was = sol.stream("effluent"), sol.stream("wastage")
    qe = np.asarray(eff.Q); m = t >= 7
    ch = {"NH3-N": eff.C_named("SNH"), "NO3-N": eff.C_named("SNO"), "TKN": derived_TKN(eff.C, model),
          "COD": derived_COD(eff.C, model), "TSS": tss(eff), "SALK": eff.C_named("SALK")}
    ch = {k: np.asarray(v) for k, v in ch.items()}; ch["TN"] = ch["TKN"] + ch["NO3-N"]
    print("\nflow-weighted means, days 7-35 (mg/L)")
    for k, v in ch.items(): print(f"  {k:6s}{tmean(v[m]*qe[m], t[m]) / tmean(qe[m], t[m]):8.3f}   range {v[m].min():.2f}-{v[m].max():.2f}")
    daily = {k: np.array([tmean((ch[k]*qe)[d*48:d*48+49], t[d*48:d*48+49]) / tmean(qe[d*48:d*48+49], t[d*48:d*48+49]) for d in range(35)]) for k in ch}
    for lo in (0, 7):
        d = lo + daily["NH3-N"][lo:].argmax(); print(f"highest daily NH3-N from day {lo+1}: {daily['NH3-N'][d]:.3f} on day {d+1} (peak instant {ch['NH3-N'].max():.3f} at t={t[ch['NH3-N'].argmax()]:.2f})")
    print("daily NH3:", daily["NH3-N"].round(2)); print("daily TSS:", daily["TSS"].round(1))
    x3 = tss(sol.stream("tank3.out"))
    print(f"MLSS tank3 mean d7-35 {tmean(x3[m], t[m]):.0f} mg/L (d0 {x3[0]:.0f}, d35 {x3[-1]:.0f})")
    w_ = tss(was) * np.asarray(was.Q) / 1000 / LB
    print(f"WAS {tmean(w_[m], t[m]):.0f} lb TSS/d at {tmean(tss(was)[m], t[m]):.0f} mg/L; effluent solids {tmean((ch['TSS']*qe)[m], t[m])/1000/LB:.0f} lb/d")
    sig = [p.signals_at(float(a), sol.state[i]) for i, a in list(enumerate(t))[336::8]]
    ts_ = t[336::8]; tot = 0
    print("signals", list(sig[0]))
    for u in ("tank2", "tank3"):
        key = [k for k in sig[0] if u in k][0]
        k = np.array([float(z[key]) for z in sig]); so = np.asarray(sol.C_named(u, "SO"))[336::8]
        o = k * (8.0 - so) * V[u] / 1000 / LB; tot += tmean(o, ts_)
        print(f"  {u}: kLa mean {k.mean():.0f} max {k.max():.0f} 1/d, DO {so.min():.2f}-{so.max():.2f}, OTR {tmean(o, ts_):.0f} lb O2/d, peak {o.max():.0f}")
    print(f"oxygen transferred {tot:.0f} lb O2/d")
    ev = p.evaluate(sol, settings=aquakin.EvaluationSettings(window=(7.0, 35.0)))
    print({k: (round(float(v["mean"]), 3), v["unit"]) for k, v in ev.effluent.items()}); print(ev.sludge, ev.energy); print(ev.notes)
    mb = p.mass_balance(sol); print(mb.summary())
    # independent oxygen check, whole 35 d: O2 = COD removed + 4.57 x N nitrified - 2.86 x N denitrified
    g = lambda st, y: tmean(np.asarray(st.Q) * np.asarray(y), t)
    no3out = g(eff, eff.C_named("SNO")) + g(was, was.C_named("SNO")); n2 = mb["N"].gas / 35
    print(f"oxygen by COD/N balance over days 0-35: {(mb['COD'].gas/35 + 4.57*(no3out+n2) - 2.86*n2)/1000/LB:.0f} lb O2/d")
