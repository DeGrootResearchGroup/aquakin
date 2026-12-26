"""Marta's digester: model, feed, lab-equivalent outputs, fit."""
import csv, numpy as np, jax, jax.numpy as jnp, aquakin, aquakin.plant as ap
from scipy.optimize import least_squares
m = aquakin.load_model("adm1"); ix = m.species_index
VL, VG = 2500., 250.
p = ap.Plant("dig", time_unit="d")
p.add_unit(ap.ADM1DigesterUnit("digester", m, volume=VL, conditions={"T": 308.15}, input_port_names=["feed"]))
p.add_influent("sludge", ap.InfluentSeries.constant(m, Q=125., X_ch=10., X_pr=11., X_li=9., X_I=14., S_IN=.01, S_IC=.01, S_cat=.02), to="digester.feed")
pn = p.parameter_names(); P0 = np.array(p.default_parameters()); P0[pn.index("adm1.V_gas")] = VG
rows = list(csv.DictReader(open("weekly_lab.csv")))
lab = {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != "week_of"}
KEYS = ["biogas_Nm3_per_d", "biogas_CH4_pct", "digester_VFA_mg_per_L_as_acetic",
        "digester_alkalinity_mg_per_L_as_CaCO3", "digester_ammonia_mgN_per_L", "digester_pH"]
Qm = lab["feed_m3_per_d"].mean()
VS = 10*np.mean(lab["feed_TS_pct"]*lab["feed_VS_pct_of_TS"]/100)          # kg/m3
CV = dict(X_ch=1.19, X_pr=1.53, X_li=2.87, X_I=1.5)                       # kg COD/kg VS (my assumption)
FEED_IN = 0.012                                                          # kmol N/m3 feed ammonia (~170 mg/L), assumed

def par(k_hyd=.25, T=35., th_h=1.035, th_m=1.07, xK=1., **kw):
    q = jnp.asarray(P0)
    def mul(q, n, f): return q.at[pn.index("adm1."+n)].multiply(f)
    for n in ("k_hyd_ch", "k_hyd_pr", "k_hyd_li"): q = q.at[pn.index("adm1."+n)].set(k_hyd)
    for n, v in kw.items(): q = q.at[pn.index("adm1."+n)].set(v)
    for n in ("k_dis", "k_hyd_ch", "k_hyd_pr", "k_hyd_li"): q = mul(q, n, th_h**(T-35))
    for n in ("su", "aa", "fa", "c4", "pro", "ac", "h2"):
        q = mul(q, "k_m_"+n, th_m**(T-35)); q = mul(q, "k_dec_"+n, th_m**(T-35))
    q = mul(q, "K_S_ac", xK); q = mul(q, "K_S_pro", xK)
    return q.at[pn.index("digester.T")].set(T+273.15)

def feed(ch, pr, li, cat, vs=VS):
    """VS shares of degradable ch/pr/li; the rest of VS is inert."""
    s = dict(X_ch=ch, X_pr=pr, X_li=li, X_I=1-ch-pr-li)
    C = jnp.zeros(len(m.species))
    for n, f in s.items(): C = C.at[ix[n]].set(f*vs*CV[n])
    return C.at[ix["S_IN"]].set(FEED_IN).at[ix["S_IC"]].set(FEED_IN).at[ix["S_cat"]].set(cat)

unit = p.units["digester"]
def outputs(y, q):
    """What the lab sheet would show. Nm3 = 0 degC, 1 atm, DRY gas."""
    g = lambda n: y[..., ix[n]]; P = lambda n: q[pn.index("adm1."+n)]
    RT = 0.083145*q[pn.index("digester.T")]
    pc, pd, ph = g("S_gas_ch4")*RT/64, g("S_gas_co2")*RT, g("S_gas_h2")*RT/16
    T = q[pn.index("digester.T")]; pw = 0.0313*jnp.exp(5290*(1/298.15-1/T))
    pt = pc+pd+ph+pw
    n = P("k_P")*(pt-P("P_atm"))*pt/P("P_atm")*P("P_atm")/RT/pt*1.0    # kmol wet/d  (Q normalised to P_atm)
    dry = n*(pc+pd+ph)*22.414
    vfa = g("S_ac")/64+g("S_pro")/112+g("S_bu")/160+g("S_va")/208          # keq/m3
    alk = g("S_cat")-g("S_an")+g("S_IN")-.26*vfa
    return jnp.stack([dry, 100*pc/(pc+pd+ph), vfa*60000, alk*50000, g("S_IN")*14000], -1)
def pH(y, q):
    f = lambda s: unit.operating_pH(s, q[:len(m.default_parameters())])
    return np.array([float(f(s)) for s in np.atleast_2d(y)])
