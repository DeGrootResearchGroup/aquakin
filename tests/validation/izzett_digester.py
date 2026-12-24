"""The shipped ``adm1`` in the digesters of Izzett et al. (1992): the feed built
from the printed analyses, the steady state, the fit at 20, 15 and 12 d and the
trivial predictions it is compared with.

The protocol (``.claude/notes/adm1-izzett-protocol.md``) fixes the choices:

- the printed VFA is all acetate; protein is what the measured organic nitrogen
  leaves after the inerts have taken ``N_I``; the rest is 55 % lipid;
- inorganic carbon and the strong ions are set so that the model's own charge
  balance gives the printed feed alkalinity and pH;
- 37 degC enters the gas and acid-base constants only, since the biological
  constants of ``adm1`` have no temperature dependence.
"""

from functools import lru_cache

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq, least_squares

import aquakin
from aquakin.core.ph_solver import equilibrium_constants
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.plant.streams import Stream
from tests.validation import izzett_reference as ref
from tests.validation.bsm2_digester_reference import GAS, V_LIQ

T_KELVIN = 273.15 + ref.T_CELSIUS
N_PER_PROTEIN = 0.098  # g N/g COD, N_aa of adm1
LIPID_SHARE = 0.55
HYDROLYSIS = ("k_hyd_ch", "k_hyd_pr", "k_hyd_li")
UPTAKE = ("k_m_su", "k_m_aa", "k_m_fa", "k_m_c4", "k_m_pro", "k_m_ac", "k_m_h2")
VFA = ("S_ac", "S_pro", "S_bu", "S_va")

#: name -> (lower, upper, shipped); ``fd`` is the biodegradable share of the
#: feed COD, which adm1 has no default for, and N_I is in g N/g COD.
RANGES = {
    "k_hyd": (0.05, 10.0, 10.0),
    "fd": (0.53, 0.72, 0.64),
    "K_S_ac": (0.04, 0.15, 0.15),
    "N_I": (0.028, 0.060, 0.060),
}
SHIPPED = {name: r[2] for name, r in RANGES.items()}
#: The weight of each fitted quantity: a share of its measured value.
WEIGHT = {"COD": 0.10, "CH4": 0.10, "VFA": 0.50, "FSA": 0.10}


@lru_cache(maxsize=1)
def model():
    return aquakin.load_model("adm1")


@lru_cache(maxsize=1)
def unit():
    return ADM1DigesterUnit(
        name="izzett", model=model(), volume=ref.V_LIQUID / 1000.0, conditions={"T": T_KELVIN}
    )


def parameters(k_hyd, K_S_ac, N_I, uptake=1.0):
    """adm1's shipped parameters with the fitted ones and the digester's size set."""
    m = model()
    p = np.array(m.default_parameters())
    index = m.param_index
    for name in HYDROLYSIS:
        p[index[name]] = k_hyd
    for name in UPTAKE:
        p[index[name]] *= uptake
    p[index["K_S_ac"]] = K_S_ac
    p[index["N_I"]] = N_I / 14.0
    p[index["V_gas"]] = ref.V_HEADSPACE / 1000.0
    # the outlet's resistance in proportion to the liquid volume, so the
    # headspace overpressure stays at the benchmark digester's
    p[index["k_P"]] *= ref.V_LIQUID / 1000.0 / V_LIQ
    return jnp.asarray(p)


def bicarbonate(S_IC, pH):
    """HCO3- and CO3-- (kmol/m3) of the total inorganic carbon at ``pH``."""
    K = equilibrium_constants(T_KELVIN)
    h, k1, k2 = 10.0**-pH, float(K["co3_1"]), float(K["co3_2"])
    d = h * h + k1 * h + k1 * k2
    return S_IC * k1 * h / d, S_IC * k1 * k2 / d


def alkalinity(S_IC, pH):
    """H2CO3* alkalinity (mg CaCO3/L)."""
    hco3, co3 = bicarbonate(S_IC, pH)
    return 50_000.0 * (hco3 + 2.0 * co3 - 10.0**-pH)


def feed(days, fd, N_I, lipid=LIPID_SHARE):
    """The digester feed as an adm1 state vector, and the nitrogen (mg N/L) that
    setting a negative protein to zero adds."""
    f, m = ref.FEED[days], model()
    organic_N = (f["TKN"] - f["FSA"]) / 1000.0  # g N/L
    X_I = (1.0 - fd) * f["COD"]
    X_pr = (organic_N - N_I * X_I) / N_PER_PROTEIN
    added_N = max(0.0, -X_pr) * N_PER_PROTEIN * 1000.0
    X_pr = max(0.0, X_pr)
    rest = f["COD"] - X_I - f["VFA"] - X_pr
    C = np.zeros(m.n_species)
    for name, value in {
        "S_ac": f["VFA"], "S_IN": f["FSA"] / 14_000.0, "X_I": X_I, "X_pr": X_pr,
        "X_li": lipid * rest, "X_ch": (1.0 - lipid) * rest,
    }.items():
        C[m.species_index[name]] = value
    S_IC = brentq(lambda c: alkalinity(c, f["pH"]) - f["alk"], 1e-6, 10.0)
    C[m.species_index["S_IC"]] = S_IC

    # the strong ions close the charge balance at the printed pH
    K, h = equilibrium_constants(T_KELVIN), 10.0 ** -f["pH"]
    hco3, co3 = bicarbonate(S_IC, f["pH"])
    acetate = f["VFA"] / 64.0 / (1.0 + h / float(K["ac"]))
    ammonium = f["FSA"] / 14_000.0 / (1.0 + float(K["nh"]) / h)
    ions = hco3 + 2.0 * co3 + acetate + float(K["w"]) / h - h - ammonium
    C[m.species_index["S_cat" if ions > 0 else "S_an"]] = abs(ions)
    return C, added_N


@jax.jit
def _rhs(C, p, Q, C_in):
    stream = Stream(Q=Q, C=C_in, model=model())
    return unit().rhs(0.0, C, {"inlet": stream}, p)


@jax.jit
def _newton_step(C, p, Q, C_in):
    r = _rhs(C, p, Q, C_in)
    return jnp.linalg.solve(jax.jacfwd(_rhs)(C, p, Q, C_in), r)


#: retention time -> the last steady state found, where Newton starts
_LAST = {}


def _steady_state(days, p, Q, C_in):
    """The steady state: Newton from the last one at this retention time when it
    converges to a digester with living methanogens, else 1000 d of integration
    from the benchmark digester's state. A failing digester can exhaust the
    steps: its state is returned as it stands, and ``drift`` in :func:`steady`
    says it is not steady."""
    m = model()
    if days in _LAST:
        C = _LAST[days]
        for _ in range(12):
            step = np.asarray(_newton_step(jnp.asarray(C), p, Q, C_in))
            if not np.isfinite(step).all():
                break
            shrink = np.where(C > 1e-12, step / np.maximum(C, 1e-12), 0.0)
            C = C - step / max(1.0, 2.0 * shrink.max())  # never past half a state
            if (np.abs(step) < 1e-7 * np.abs(C) + 1e-10).all():
                if C.min() >= -1e-12 and C[m.species_index["X_ac"]] > 1e-3:
                    _LAST[days] = C
                    return C
                break
    C = np.asarray(_integrate(m.default_concentrations(), p, Q, C_in))
    _LAST[days] = C
    return C


@jax.jit
def _integrate(C0, p, Q, C_in):
    return diffrax.diffeqsolve(
        diffrax.ODETerm(lambda t, C, a: _rhs(C, p, Q, C_in)), diffrax.Kvaerno5(),
        t0=0.0, t1=1000.0, dt0=None, y0=C0,
        stepsize_controller=diffrax.PIDController(rtol=1e-7, atol=1e-10),
        max_steps=20_000, throw=False, saveat=diffrax.SaveAt(t1=True),
    ).ys[-1]


@lru_cache(maxsize=4096)
def steady(days, k_hyd, fd, K_S_ac, N_I, lipid=LIPID_SHARE, uptake=1.0):
    """The compared quantities at the steady state (1000 d from the benchmark's)."""
    m = unit().model  # built here, not inside a trace
    s = m.species_index
    C_in, added_N = feed(days, fd, N_I, lipid)
    p = parameters(k_hyd, K_S_ac, N_I, uptake)
    Q = ref.FEED[days]["Q"] / 1000.0  # m3/d
    C = _steady_state(days, p, jnp.asarray(Q), jnp.asarray(C_in))
    drift = np.abs(np.asarray(_rhs(jnp.asarray(C), p, jnp.asarray(Q), jnp.asarray(C_in))))
    no_cod = {"S_IC", "S_IN", "S_cat", "S_an", *GAS}
    liquid = [i for name, i in s.items() if name not in no_cod]
    pH = float(unit().operating_pH(jnp.asarray(C), p))
    COD = C[liquid].sum()
    gas_COD = Q * (C_in[liquid].sum() - COD) * 1000.0  # g COD/d
    # an acidified digester's gas is hydrogen, not methane
    gas_COD *= C[s["S_gas_ch4"]] / (C[s["S_gas_ch4"]] + C[s["S_gas_h2"]])
    RT = 0.083145 * T_KELVIN
    ch4, co2 = RT / 64.0 * C[s["S_gas_ch4"]], RT * C[s["S_gas_co2"]]
    return {
        "COD": float(COD), "CH4": float(gas_COD), "VFA": float(sum(C[s[n]] for n in VFA)),
        "FSA": float(C[s["S_IN"]] * 14_000.0), "pH": pH, "alk": float(alkalinity(C[s["S_IC"]], pH)),
        "CH4_share": float(ch4 / (ch4 + co2)), "added_N": added_N, "drift": float(drift.max()),
    }


def measured(days):
    d = dict({**ref.MEASURED, **ref.TEST_MEASURED}[days])
    d["CH4"] = ref.methane_cod(d)
    return d


def fit(start):
    """Weighted least squares at the three fitting retention times, from the
    ``start`` values, in scaled coordinates (the hydrolysis rate as its log)."""
    names = tuple(RANGES)
    lo = np.array([np.log(RANGES["k_hyd"][0]), *(RANGES[n][0] for n in names[1:])])
    hi = np.array([np.log(RANGES["k_hyd"][1]), *(RANGES[n][1] for n in names[1:])])

    def values(u):
        x = lo + np.clip(u, 0.0, 1.0) * (hi - lo)
        return dict(zip(names, (float(np.exp(x[0])), *map(float, x[1:])), strict=True))

    def residuals(u):
        v, r = values(u), []
        for days in ref.FIT_DAYS:
            got, want = steady(days, **v), measured(days)
            r += [(got[q] - want[q]) / (w * want[q]) for q, w in WEIGHT.items()]
        return np.array(r)

    x0 = np.array([np.log(start["k_hyd"]), *(start[n] for n in names[1:])])
    u0 = np.clip((x0 - lo) / (hi - lo), 0.02, 0.98)
    sol = least_squares(residuals, u0, bounds=(0.0, 1.0), diff_step=1e-4, xtol=1e-9, ftol=1e-12, gtol=1e-10, max_nfev=60)
    return values(sol.x), 2.0 * sol.cost, sol


def trivial():
    """What assuming no change from the fitting retention times predicts at the
    test ones, from the mean of the three fitting points."""
    fit_days = ref.FIT_DAYS
    m = {d: measured(d) for d in fit_days}

    def mean(f):
        return float(np.mean([f(ref.FEED[d], m[d]) for d in fit_days]))

    removed = mean(lambda f, r: 1.0 - r["COD"] / f["COD"])
    methane = mean(lambda f, r: r["CH4"] / (f["Q"] * f["COD"]))
    released = mean(lambda f, r: (r["FSA"] - f["FSA"]) / (f["TKN"] - f["FSA"]))
    same = {q: mean(lambda f, r, q=q: r[q]) for q in ("VFA", "pH", "alk")}
    out = {}
    for d in ref.TEST_DAYS:
        f = ref.FEED[d]
        out[d] = {
            "COD": f["COD"] * (1.0 - removed), "CH4": methane * f["Q"] * f["COD"],
            "FSA": f["FSA"] + released * (f["TKN"] - f["FSA"]), **same,
        }
    return out


#: Pass bars: relative for COD, methane, ammonium and alkalinity, absolute for pH;
#: for VFA a factor of 2 or 0.05 g COD/L, whichever is wider.
BARS = {"COD": 0.10, "CH4": 0.10, "FSA": 0.10, "alk": 0.15, "pH": 0.15}
VFA_FACTOR, VFA_ABS = 2.0, 0.050
GROUPS = {
    "COD and methane": ("COD", "CH4"),
    "VFA": ("VFA",),
    "ammonium": ("FSA",),
    "pH and alkalinity": ("pH", "alk"),
}


def within_bar(quantity, value, reference):
    """Whether ``value`` is inside the pass bar around ``reference``."""
    if quantity == "VFA":
        ratio = max(value, reference) / min(value, reference)
        return ratio <= VFA_FACTOR or abs(value - reference) <= VFA_ABS
    bar = BARS[quantity] * (1.0 if quantity == "pH" else reference)
    return abs(value - reference) <= bar


def discriminating(prediction, unchanged):
    """The quantities whose prediction leaves the bar around the trivial one,
    of each group: a group with none is not a test."""
    return {
        group: tuple(q for q in quantities if not within_bar(q, prediction[q], unchanged[q]))
        for group, quantities in GROUPS.items()
    }


def score(predictions, unchanged):
    """The protocol's scoring of ``predictions`` (retention time -> quantities)
    beside the trivial rule's ``unchanged``.

    Returns the groups' outcomes (``True`` pass, ``False`` miss, ``None`` not a
    test), the quantities' outcomes and the verdict.
    """
    last = min(ref.TEST_DAYS)
    tells = discriminating(predictions[last], unchanged[last])
    quantities, groups = {}, {}
    for group, members in GROUPS.items():
        for q in members:
            inside = {d: within_bar(q, predictions[d][q], measured(d)[q]) for d in ref.TEST_DAYS}
            target = measured(last)[q]
            nearer = abs(predictions[last][q] - target) < abs(unchanged[last][q] - target)
            quantities[q] = {
                "inside": inside, "nearer": nearer,
                "pass": all(inside.values()) and (nearer or q not in tells[group]),
            }
        groups[group] = all(quantities[q]["pass"] for q in members) if tells[group] else None
    counted = [passed for passed in groups.values() if passed is not None]
    if len(counted) < 2:
        verdict = "no test"
    elif all(counted):
        verdict = "predicts shorter retention times"
    elif sum(counted) >= 2:
        verdict = "partial"
    else:
        verdict = "misses"
    return groups, quantities, verdict
