"""(with the solids held at days 7 and 14, by hand from the states) BSM1 by the benchmark's dynamic protocol: steady state under the constant influent, 14 d of dry weather,
then 14 d of <profile>, scored on days 7-14 (15 min saves).
python run.py <open|closed> <dry|rain|storm> <bench|textbook|default> ; PYTHONPATH selects the version.
bench: BSM1's 15 C constants, settler flux "takacs", as tests/validation. textbook: asm1's 20 C defaults, same settler.
default: whatever build_bsm1 gives with no parameter or settler argument (what a user gets)."""
import sys, json, warnings; warnings.simplefilter("ignore")
import numpy as np, jax.numpy as jnp, aquakin
from aquakin.plant.bsm import build_bsm1, build_bsm1_closed_loop, evaluate_bsm1, load_bsm1_influent
from aquakin.plant.bsm.bsm1 import BSM1_Q_AVG
from aquakin.plant.bsm.bsm2 import BSM2_ASM1_PARAMETERS as B
loop, prof, var = sys.argv[1:4]
F = dict(SI=30., SS=69.5, XI=51.2, XS=202.32, XB_H=28.17, SNH=31.56, SND=6.95, XND=10.59, SALK=7.)
m = aquakin.load_model("asm1"); x = m.species_index
def plant(feed):
    kw = {} if var in ("default", "old_default") else dict(settler_interface_flux="takacs")
    p = (build_bsm1 if loop == "open" else build_bsm1_closed_loop)(m, **kw)
    p.add_influent("feed", feed, to=p.influent_endpoint)
    if var == "default": q = p.default_parameters()
    else: q = p.parameter_values({f"asm1.{k}": v for k, v in (B.items() if var == "bench" else zip(m.parameters, [float(v) for v in m.default_parameters()]))})
    return p, q
p, q = plant(m.influent(F, Q=BSM1_Q_AVG)); ss = p.steady_state(q)
pd, q = plant(load_bsm1_influent("dry", m)); y = pd.solve((0., 14.), jnp.asarray([14.]), params=q, y0=ss.state).final_state
pw, q = plant(load_bsm1_influent(prof, m)); s = pw.solve((0., 14.), jnp.linspace(7., 14., 673), params=q, y0=y)
e = evaluate_bsm1(pw, s, q); st = pw.stream(s, pw.effluent_endpoint, q); C = np.asarray(st.C); Q = np.asarray(st.Q).ravel(); t = np.asarray(s.t)
P = dict(zip([n.split(".")[-1] for n in pw.parameter_names() if n.startswith("asm1.")], [float(v) for n, v in zip(pw.parameter_names(), q) if n.startswith("asm1.")]))
c = lambda n: C[:, x[n]]
TSS = .75 * sum(c(n) for n in ("XI", "XS", "XB_H", "XB_A", "XP")); COD = sum(c(n) for n in ("SI", "SS", "XI", "XS", "XB_H", "XB_A", "XP"))
TKN = c("SNH") + c("SND") + c("XND") + P["i_XB"] * (c("XB_H") + c("XB_A")) + P["i_XP"] * (c("XI") + c("XP"))
BOD = .25 * (c("SS") + c("XS") + (1 - P["f_P"]) * (c("XB_H") + c("XB_A"))); TN = TKN + c("SNO")
av = lambda v: float(np.trapezoid(Q * v, t) / np.trapezoid(Q, t)); pct = lambda v, l: float(100 * np.trapezoid((v > l) * 1., t) / (t[-1] - t[0]))
out = dict(converged=bool(ss.converged), Q=float(np.trapezoid(Q, t) / 7), SNH=av(c("SNH")), SNO=av(c("SNO")), TKN=av(TKN), TN=av(TN), COD=av(COD), BOD=av(BOD), TSS=av(TSS),
    EQI=e.eqi, OCI=e.oci, AE=e.aeration_energy, PE=e.pumping_energy, ME=e.mixing_energy, sludge=e.sludge_production,
    SNH_over4=pct(c("SNH"), 4.), TN_over18=pct(TN, 18.), TSS_over30=pct(TSS, 30.), SNH95=float(np.percentile(c("SNH"), 95)), TN95=float(np.percentile(TN, 95)), TSS95=float(np.percentile(TSS, 95)))
inv = 0.
for u, names in pw.state_names().items():
    st = np.asarray(s.unit_state(u)); un = pw.units[u]
    if len(names) == len(m.species): inv = inv + un.volume * .75 * sum(st[:, x[n]] for n in ("XI", "XS", "XB_H", "XB_A", "XP"))
    elif u == "clarifier":
        V = un.area * un.height / un.n_layers
        for j, n in enumerate(names):
            sp = n.split(".", 1)[1]
            if sp == "TSS": inv = inv + V * st[:, j]
            elif sp in ("XI", "XS", "XB_H", "XB_A", "XP"): inv = inv + V * .75 * st[:, j]
d = float(inv[-1] - inv[0]) / 1000 / 7
out.update(inventory_day7=float(inv[0]) / 1000, inventory_day14=float(inv[-1]) / 1000, change_kg_per_d=d, sludge_published_def=e.sludge_production + d, OCI_published_def=e.oci + 5 * d)
print(aquakin.__file__.split("/")[-3], loop, prof, var, json.dumps({k: round(float(v), 4) for k, v in out.items()}), flush=True)
