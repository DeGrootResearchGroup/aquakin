"""(with the benchmark sensors and actuator; "noise" adds unit-variance white noise at 1 min, our own draw, not the published file) BSM1 by the benchmark's dynamic protocol: steady state under the constant influent, 14 d of dry weather,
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
from aquakin.plant import NoiseRecord
g = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 1); tn = np.arange(0., 14. + 1e-9, 1 / 1440.)
NOISE = {k: NoiseRecord(tn, g.standard_normal(tn.size)) for k in ("do", "nitrate")}
def plant(feed, noisy=False):
    kw = dict(settler_interface_flux="takacs", sensors="benchmark")
    if noisy and var == "noise": kw["noise"] = NOISE
    p = (build_bsm1 if loop == "open" else build_bsm1_closed_loop)(m, **kw)
    p.add_influent("feed", feed, to=p.influent_endpoint)
    if var == "default": q = p.default_parameters()
    else: q = p.parameter_values({f"asm1.{k}": v for k, v in (B.items() if True else zip(m.parameters, m.default_parameters()))})
    return p, q
p, q = plant(m.influent(F, Q=BSM1_Q_AVG)); ss = p.steady_state(q)
pd, q = plant(load_bsm1_influent("dry", m), True); y = pd.solve((0., 14.), jnp.asarray([14.]), params=q, y0=ss.state, integrator=aquakin.IntegratorConfig(max_steps=1_000_000)).final_state
pw, q = plant(load_bsm1_influent(prof, m), True); s = pw.solve((0., 14.), jnp.linspace(7., 14., 673), params=q, y0=y, integrator=aquakin.IntegratorConfig(max_steps=1_000_000))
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
print(aquakin.__file__.split("/")[-3], loop, prof, var, json.dumps({k: round(float(v), 4) for k, v in out.items()}), flush=True)
