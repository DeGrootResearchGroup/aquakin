"""The shipped ``adm1`` in the laboratory digester of Siegrist et al. (2002),
Fig. 9a: the feed built from the printed averages, the run through both cuts in
retention time, the fit at 17.5 and 8.7 d, the trivial rule, the pass bars and
the scoring.

The protocol (``.claude/notes/adm1-siegrist-protocol.md``) fixes the feed, the
fitted constants and their ranges, the weights, the bars and the verdict. Run
``python -m tests.validation.siegrist_step`` to write ``siegrist_step_predictions.json``.

Choices the protocol leaves open, settled before the 5.3 d data were opened:

1. *Gas volume.* 24.79 L/mol, 25 degC at 1 bar (the axis states no conditions).
   At 1 atm it would be 24.47 L/mol, 1.3 % less gas.
2. *Gas flow.* The outlet's flow times the dry gases (H2, CH4, CO2) in the
   headspace, at the instant of the measurement, not a mean over the day before.
3. *Pressure.* 0.95 bar is the pressure outside the outlet valve (``P_atm``);
   ``k_P`` is scaled by liquid volume from the benchmark digester's, which leaves
   the headspace a small overpressure.
4. *Change times.* 16.4 and 36.4 d, read from where the arrow heads meet. The
   feed flow changes at once; the feed's composition never does.
5. *Data.* Fit and score use the mean of the two readings.
6. *Steady state at the start.* 1000 d at 17.5 d from ``adm1``'s default state,
   then Newton steps.
7. *Cost.* Per quantity, the mean over its points of (error / weight)^2; the
   three means are added. Propionate has no point at 17.5 d and acetate has one.
8. *Weights of the acids.* 50 % of the value or 20 g COD/m3, whichever is larger;
   the 20 applies to every propionate value, and to acetate before day 27.
9. *Standard errors.* Of this estimator, if every point's error is independent
   and as large as its weight (``se``); and with the errors of each quantity
   scaled to the misfit that was found (``se_scaled``). The first one decides
   whether a constant is identified.
10. *On a bound*: within 0.1 % of the range from it.
11. *The three starts*: near the lower ends, the middles and the upper ends of
    the ranges. The one with the lowest cost is reported.
12. *Biomass and ions in the feed*: no biomass, as the protocol lists none;
    valerate, butyrate and dissolved gases zero. The ions that close the charge
    balance go to ``S_cat`` if positive, else to ``S_an``.
13. *All degradable COD as particulate* (sensitivity run): the degradable COD less
    the printed acids goes to the particulates in the same split. That run and
    the one with acids as g COD are refitted, as those with other rates are.
14. *Shipped constants*: ``N_I`` still follows the feed's nitrogen, since the
    protocol makes it an input, and the hydrolysis rate is the shipped 10 1/d.
15. *"Differ by more than the bar"* (step 4): gas by more than 10 % of the trivial
    value, acids by more than a factor of 1.5 either way. The trivial rule's gas
    is the mean over the 8.7 d points per COD fed, times the feed at 5.3 d.
16. *Stretch of step 4*: day 36.4 to 50 on the stored grid of 0.1 d; the highest
    value is the highest on that grid. Between grid times (scoring) the
    prediction is interpolated linearly.
17. *Nearer the measurement*: by absolute error for gas, by ratio for the acids,
    as their bars are.
18. *Reading error* of a quantity: the largest spread between the two readings of
    its points in the scoring window. It is compared with the gap in each number
    (mean, highest) at the measured times, and drops that number alone.
19. *A group whose telling numbers are all dropped* by the rules of section 1 does
    not count.
"""

import json
from functools import lru_cache
from pathlib import Path

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

import aquakin
from aquakin.core.ph_solver import equilibrium_constants
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.plant.streams import Stream
from tests.validation import siegrist_step_reference as ref
from tests.validation.bsm2_digester_reference import V_LIQ

PROTOCOL_SHA256 = "dafcbf5b72706f279c7f485048b72844401cbc3a8fc4fa897ec160412d1e148d"
PREDICTIONS = Path(__file__).with_name("siegrist_step_predictions.json")

T_KELVIN = 273.15 + ref.T_CELSIUS
MOLAR_VOLUME = 0.083145 * 298.15  # L/mol: 25 degC and 1 bar
P_TOTAL = 0.95  # bar
V_HEADSPACE = 2.8  # L
S_IC_FEED = 0.001  # kmol/m3
COD_OF_ACID = {"acetate": 1.07, "propionate": 1.51}  # g COD/g
N_I_RANGE = (0.028, 0.060)  # g N/g COD, outside which there is no test

HYDROLYSIS = ("k_hyd_ch", "k_hyd_pr", "k_hyd_li")
K_HYD = 0.25  # 1/d
#: name -> (lower, upper); ``share`` is the degradable share of the feed COD.
RANGES = {"share": (0.50, 0.70), "K_S_ac": (0.04, 0.15), "K_S_pro": (0.02, 0.10)}
STARTS = ((0.1, 0.1, 0.1), (0.5, 0.5, 0.5), (0.9, 0.9, 0.9))  # as shares of the ranges
SHIPPED = {"share": 0.60, "K_S_ac": 0.15, "K_S_pro": 0.10}
SHIPPED_K_HYD = 10.0

#: The ammonia pKa adm1 shipped with when the predictions were committed. It is set
#: explicitly so that they stay reproducible: 0.0004 less moves acetate by 0.13 %.
PKA_IN = 8.955

QUANTITIES = ("gas", "acetate", "propionate")
#: The stored grid; it holds both change times and every whole day.
GRID = np.round(np.arange(0.0, ref.END + 0.05, 0.1), 1)


@lru_cache(maxsize=1)
def model():
    return aquakin.load_model("adm1")


@lru_cache(maxsize=1)
def unit():
    return ADM1DigesterUnit(
        name="siegrist", model=model(), volume=ref.V_LIQUID / 1000.0, conditions={"T": T_KELVIN}
    )


def readings(quantity):
    """Day -> the two readings of each point at 17.5 and 8.7 d."""
    return {"gas": ref.GAS, "acetate": ref.ACETATE, "propionate": ref.PROPIONATE}[quantity]


def measured(points):
    """Days and values (the mean of the two readings) of ``points``."""
    days = np.array(sorted(points), float)
    return days, np.array([np.mean(points[d]) for d in sorted(points)])


def feed(share, soluble=True, acids_as_cod=False):
    """The feed as an ``adm1`` state vector, and its ``N_I`` in g N/g COD.

    ``soluble=False`` puts the degradable COD that is not acetate or propionate
    into the particulates; ``acids_as_cod`` reads the printed acids as g COD.
    """
    m, scale = model(), ref.COD_FIG_9A / ref.FEED["COD"]
    acid = {
        name: ref.FEED[name] * scale * (1.0 if acids_as_cod else factor)
        for name, factor in COD_OF_ACID.items()
    }
    degradable = share * ref.COD_FIG_9A
    hydrolyzed = (degradable / 2.0 if soluble else sum(acid.values())) - sum(acid.values())
    particulate = degradable - hydrolyzed - sum(acid.values())
    split = ref.PRODUCTS
    S_IN = ref.FEED["ammonium"] * scale  # g N/L
    values = {
        "S_ac": acid["acetate"], "S_pro": acid["propionate"], "S_IC": S_IC_FEED,
        "S_IN": S_IN / 14.0,
        "S_aa": split["aa"] * hydrolyzed, "S_fa": split["fa"] * hydrolyzed,
        "S_su": split["su"] * hydrolyzed, "S_I": split["I"] * hydrolyzed,
        "X_pr": split["aa"] * particulate, "X_li": split["fa"] * particulate,
        "X_ch": split["su"] * particulate,
        "X_I": split["I"] * particulate + (1.0 - share) * ref.COD_FIG_9A,
    }  # fmt: skip
    N_aa = 14.0 * float(m.default_parameters()[m.param_index["N_aa"]])
    organic_N = ref.FEED["nitrogen"] * scale - S_IN - N_aa * (values["S_aa"] + values["X_pr"])
    N_I = organic_N / (values["S_I"] + values["X_I"])

    # the strong ions close the model's charge balance at the printed pH
    K, h = equilibrium_constants(T_KELVIN), 10.0 ** -ref.FEED["pH"]
    k1, k2 = float(K["co3_1"]), float(K["co3_2"])
    carbonate = S_IC_FEED * (k1 * h + 2.0 * k1 * k2) / (h * h + k1 * h + k1 * k2)
    acetate = values["S_ac"] / 64.0 / (1.0 + h / float(K["ac"]))
    propionate = values["S_pro"] / 112.0 / (1.0 + h / float(K["pro"]))
    ammonium = values["S_IN"] / (1.0 + float(K["nh"]) / h)
    ions = carbonate + acetate + propionate + float(K["w"]) / h - h - ammonium
    values["S_cat" if ions > 0 else "S_an"] = abs(ions)

    C = np.zeros(m.n_species)
    for name, value in values.items():
        C[m.species_index[name]] = value
    return C, N_I


def parameters(K_S_ac, K_S_pro, N_I, k_hyd=K_HYD):
    """``adm1``'s shipped parameters with the fitted ones, the hydrolysis rate,
    the ammonia pKa and the digester's size and pressure set."""
    m = model()
    p, index = np.array(m.default_parameters()), m.param_index
    for name in HYDROLYSIS:
        p[index[name]] = k_hyd
    p[index["K_S_ac"]], p[index["K_S_pro"]], p[index["N_I"]] = K_S_ac, K_S_pro, N_I / 14.0
    p[index["pKa_IN"]] = PKA_IN
    p[index["P_atm"]], p[index["V_gas"]] = P_TOTAL, V_HEADSPACE / 1000.0
    p[index["k_P"]] *= ref.V_LIQUID / 1000.0 / V_LIQ
    return jnp.asarray(p)


def _rhs(t, C, args):
    p, Q, C_in = args
    return unit().rhs(t, C, {"inlet": Stream(Q=Q, C=C_in, model=model())}, p)


@jax.jit
def _integrate(C0, args, ts, rtol=1e-8):
    return diffrax.diffeqsolve(
        diffrax.ODETerm(_rhs), diffrax.Kvaerno5(), t0=ts[0], t1=ts[-1], dt0=None, y0=C0, args=args,
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=1e-3 * rtol),
        max_steps=20_000, saveat=diffrax.SaveAt(ts=ts),
    ).ys


@jax.jit
def _newton_step(C, args):
    return jnp.linalg.solve(jax.jacfwd(_rhs, argnums=1)(0.0, C, args), _rhs(0.0, C, args))


def flow(retention):
    return jnp.asarray(ref.V_LIQUID / 1000.0 / retention)  # m3/d


def steady_state(p, C_in, retention):
    """The steady state reached in 1000 d from the default state, polished."""
    args = (p, flow(retention), C_in)
    C = _integrate(model().default_concentrations(), args, jnp.array([0.0, 1000.0]), 1e-6)[-1]
    for _ in range(5):
        C = C - _newton_step(C, args)
    drift = np.abs(np.asarray(_rhs(0.0, C, args))).max()
    if not drift < 1e-8 or float(C.min()) < -1e-9:
        raise RuntimeError(f"no steady state at {retention} d: drift {drift:g}")
    return C


def gas_flow(C, p):
    """Dry biogas (L/d at 25 degC and 1 bar) from states of shape (..., species)."""
    s, i = model().species_index, model().param_index
    p = np.asarray(p)
    moles = C[..., s["S_gas_h2"]] / 16.0 + C[..., s["S_gas_ch4"]] / 64.0 + C[..., s["S_gas_co2"]]
    # R_T and p_h2o are the model's 35 degC values, the digester's temperature
    P_gas = p[i["R_T"]] * moles + p[i["p_h2o"]]
    outflow = p[i["k_P"]] * np.maximum(0.0, P_gas - p[i["P_atm"]])  # m3/d
    return outflow * moles * MOLAR_VOLUME * 1000.0  # m3/d -> L/d


def run(share, K_S_ac, K_S_pro, k_hyd=K_HYD, **feed_options):
    """The digester from its steady state at 17.5 d to day 50: the three
    quantities on :data:`GRID` (L/d and g COD/m3), and the steady state's checks."""
    unit()  # built here, not inside a trace
    C_in, N_I = feed(share, **feed_options)
    p, C_in = parameters(K_S_ac, K_S_pro, N_I, k_hyd), jnp.asarray(C_in)
    C0 = C = steady_state(p, C_in, ref.RETENTION[0])
    # nothing moves until the first change: the steady state itself, not a solve
    states = [np.tile(np.asarray(C0), (int((ref.CHANGES[0] > GRID).sum()), 1))]
    for retention, start, stop in zip(
        ref.RETENTION[1:], ref.CHANGES, (ref.CHANGES[1], ref.END), strict=True
    ):
        ts = GRID[(start <= GRID) & (stop >= GRID)]
        ys = np.asarray(_integrate(C, (p, flow(retention), C_in), jnp.asarray(ts)))
        states.append(ys[:-1] if stop < ref.END else ys)
        C = jnp.asarray(ys[-1])
    states = np.concatenate(states)
    s = model().species_index
    return {
        "gas": gas_flow(states, p),
        "acetate": 1000.0 * states[:, s["S_ac"]],
        "propionate": 1000.0 * states[:, s["S_pro"]],
        "N_I": N_I,
        "at_17.5_d": {
            "pH": float(unit().operating_pH(C0, p)),
            "ammonium": float(14_000.0 * C0[s["S_IN"]]),
            "alkalinity": 1000.0 * bicarbonate(C0, p),
        },
    }


def bicarbonate(C, p):
    """HCO3- and CO3-- charge of a state (kmol/m3)."""
    K, h = equilibrium_constants(T_KELVIN), 10.0 ** -float(unit().operating_pH(C, p))
    k1, k2 = float(K["co3_1"]), float(K["co3_2"])
    S_IC = float(C[model().species_index["S_IC"]])
    return S_IC * (k1 * h + 2.0 * k1 * k2) / (h * h + k1 * h + k1 * k2)


def weight(quantity, value):
    """The protocol's weight of a measured point: the error it allows."""
    return 0.10 * value if quantity == "gas" else np.maximum(0.50 * value, 20.0)


def residuals(result):
    """quantity -> (model - measured) / weight at each fitted point."""
    out = {}
    for q in QUANTITIES:
        days, values = measured(readings(q))
        out[q] = (np.interp(days, GRID, result[q]) - values) / weight(q, values)
    return out


def fit(start, **options):
    """Least squares from ``start`` (shares of the ranges): the constants, their
    standard errors and correlations, and the cost."""
    names = tuple(RANGES)
    lo, hi = np.array([RANGES[n] for n in names]).T

    def values(u):
        return dict(zip(names, map(float, lo + np.clip(u, 0.0, 1.0) * (hi - lo)), strict=True))

    def scaled(u):
        r = residuals(run(**values(u), **options))
        return np.concatenate([r[q] / np.sqrt(r[q].size) for q in QUANTITIES])

    def jacobian(u):
        """Central differences, one-sided at a bound. The step is absolute: one in
        proportion to ``u`` would vanish in the solver's error at a lower bound."""
        columns = []
        for j in range(u.size):
            up, down = u.copy(), u.copy()
            up[j], down[j] = min(1.0, u[j] + 2e-3), max(0.0, u[j] - 2e-3)
            columns.append((scaled(up) - scaled(down)) / (up[j] - down[j]))
        return np.stack(columns, axis=1)

    sol = least_squares(
        scaled, start, jac=jacobian, bounds=(0.0, 1.0), xtol=1e-7, ftol=1e-9, gtol=1e-7
    )
    r = residuals(run(**values(sol.x), **options))
    J = sol.jac / (hi - lo)
    inverse = np.linalg.inv(J.T @ J)
    size = np.concatenate([np.full(r[q].size, 1.0 / r[q].size) for q in QUANTITIES])
    misfit = np.concatenate([np.full(r[q].size, np.mean(r[q] ** 2)) for q in QUANTITIES])
    cov = inverse @ (J.T * size @ J) @ inverse
    scaled_cov = inverse @ (J.T * (size * misfit) @ J) @ inverse
    se = np.sqrt(np.diag(cov))
    correlation = cov / np.outer(se, se)
    x = np.array(list(values(sol.x).values()))
    on_bound = (x - lo < 1e-3 * (hi - lo)) | (hi - x < 1e-3 * (hi - lo))
    return {
        "constants": values(sol.x),
        "se": dict(zip(names, map(float, se), strict=True)),
        "se_scaled": dict(zip(names, map(float, np.sqrt(np.diag(scaled_cov))), strict=True)),
        "correlation": {
            f"{names[i]}, {names[j]}": float(correlation[i, j]) for i, j in ((0, 1), (0, 2), (1, 2))
        },
        "on_bound": [n for n, b in zip(names, on_bound, strict=True) if b],
        "identified": [
            n for n, b, s, v in zip(names, on_bound, se, x, strict=True) if not b and s <= v / 2
        ],
        "cost": float(2.0 * sol.cost),
        "mean_square": {q: float(np.mean(r[q] ** 2)) for q in QUANTITIES},
    }


def checks_out(result):
    """The protocol's check before predicting: pH and ammonium at 17.5 d."""
    at = result["at_17.5_d"]
    return 6.8 <= at["pH"] <= 7.5 and 500.0 <= at["ammonium"] <= 1000.0


# --- Scoring ---------------------------------------------------------------
#: The scored numbers of each group.
GROUPS = {
    "gas": ("gas mean",),
    "acetate": ("acetate mean", "acetate highest"),
    "propionate": ("propionate mean", "propionate highest"),
}
GAS_BAR, ACID_FACTOR = 0.10, 1.5
MIN_POINTS = 4


def mean_over(days, values):
    """The time mean by trapezoid."""
    return float(np.trapezoid(values, days) / (days[-1] - days[0]))


def number(name, days, values):
    return mean_over(days, values) if name.endswith("mean") else float(np.max(values))


def fitted_period(quantity, period):
    """Days and values of the first (0) or second (1) retention time."""
    days, values = measured(readings(quantity))
    inside = (days < ref.CHANGES[0]) if period == 0 else (days > ref.CHANGES[0])
    return days[inside], values[inside]


def trivial():
    """What assuming no change from the 8.7 d period predicts at 5.3 d."""
    out = {n: number(n, *fitted_period(q, 1)) for q, names in GROUPS.items() for n in names}
    out["gas mean"] *= ref.RETENTION[1] / ref.RETENTION[2]
    return out


def over_stretch(series):
    """The scored numbers of a run from the second change to day 50."""
    late = ref.CHANGES[1] <= GRID
    return {
        n: number(n, GRID[late], np.asarray(series[q])[late])
        for q, names in GROUPS.items() for n in names
    }  # fmt: skip


def _ratio(a, b):
    return max(a, b) / min(a, b)


def within_bar(name, value, reference):
    if name.startswith("gas"):
        return abs(value - reference) <= GAS_BAR * reference
    return _ratio(value, reference) <= ACID_FACTOR


def nearer(name, prediction, other, target):
    if name.startswith("gas"):
        return abs(prediction - target) < abs(other - target)
    return _ratio(prediction, target) < _ratio(other, target)


def telling(prediction, unchanged):
    """group -> the numbers in which model and trivial rule differ by more than
    the bar. A group with none does not count (step 4)."""
    return {
        group: [n for n in names if not within_bar(n, prediction[n], unchanged[n])]
        for group, names in GROUPS.items()
    }


def score(series, unchanged, tells, data):
    """Score the committed prediction.

    Parameters
    ----------
    series : dict[str, array]
        The central run on :data:`GRID`.
    unchanged : dict[str, float]
        The trivial prediction (:func:`trivial`).
    tells : dict[str, list[str]]
        The committed step-4 decision (:func:`telling`).
    data : dict[str, dict[float, tuple[float, float]]]
        quantity -> day -> the two readings, for the points at 5.3 d.

    Returns
    -------
    dict
        ``numbers`` (measured, predicted, trivial, outcome, or the reason a number
        is only reported), ``groups`` (``True`` / ``False``, ``None`` when the
        group does not count) and ``verdict``.
    """
    numbers, groups = {}, {}
    for group, names in GROUPS.items():
        points = data[group]
        days, values = measured(points)
        at_points = np.interp(days, GRID, series[group])
        reading_error = max(abs(a - b) for a, b in points.values())
        for n in names:
            target, predicted = number(n, days, values), number(n, days, at_points)
            reason = None
            if len(points) < MIN_POINTS:
                reason = "fewer than 4 points"
            elif reading_error > abs(predicted - unchanged[n]) / 4.0:
                reason = "reading error above a quarter of the gap"
            inside = within_bar(n, predicted, target)
            closer = nearer(n, predicted, unchanged[n], target)
            numbers[n] = {
                "measured": target, "predicted": predicted, "trivial": unchanged[n],
                "trivial_inside": within_bar(n, unchanged[n], target),
                "inside": inside, "nearer": closer, "not_scored": reason,
                "pass": inside and (closer or n not in tells[group]),
            }  # fmt: skip
        scored = [n for n in names if numbers[n]["not_scored"] is None]
        counts = any(n in tells[group] for n in scored)
        groups[group] = all(numbers[n]["pass"] for n in scored) if counts else None
    return {"numbers": numbers, "groups": groups, "verdict": verdict(groups)}


def verdict(groups):
    counted = [passed for passed in groups.values() if passed is not None]
    if len(counted) < 2:
        return "no test"
    if all(counted):
        return "predicts it"
    return "partial" if sum(counted) >= 2 else "misses"


# --- Writing the predictions ------------------------------------------------
#: The sensitivity runs, each refitted: name -> options of :func:`run`.
SENSITIVITY = {
    "hydrolysis 0.5 1/d": {"k_hyd": 0.5},
    "hydrolysis 10 1/d": {"k_hyd": 10.0},
    "all degradable COD particulate": {"soluble": False},
    "acids read as g COD": {"acids_as_cod": True},
}


def _record(result, unchanged):
    prediction = over_stretch(result)
    return {
        "N_I": round(result["N_I"], 6),
        "at_17.5_d": {k: float(f"{v:.6g}") for k, v in result["at_17.5_d"].items()},
        "over_5.3_d": {k: float(f"{v:.6g}") for k, v in prediction.items()},
        "telling": telling(prediction, unchanged),
        **{q: [float(f"{v:.6g}") for v in result[q]] for q in QUANTITIES},
    }


def _rounded(value):
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    return float(f"{value:.8g}") if isinstance(value, float) else value


def predictions():
    """Fit, check the feed, predict, and decide which groups count."""
    fits = [fit(start) for start in STARTS]
    best = min(fits, key=lambda f: f["cost"])
    central = run(**best["constants"])
    if not N_I_RANGE[0] <= central["N_I"] <= N_I_RANGE[1] or not checks_out(central):
        raise RuntimeError(f"stop: N_I {central['N_I']:.4f}, {central['at_17.5_d']}, {best}")
    unchanged = trivial()
    out = {
        "protocol_sha256": PROTOCOL_SHA256,
        "grid": {"start": 0.0, "stop": ref.END, "step": 0.1, "unit": "d"},
        "units": {"gas": "L/d, dry, 25 degC, 1 bar", "acids": "g COD/m3", "K_S": "kg COD/m3"},
        "fit": _rounded(best),
        "fits_from_each_start": [
            _rounded({"constants": f["constants"], "cost": f["cost"]}) for f in fits
        ],
        "trivial": _rounded(unchanged),
        "groups_that_count": [
            g for g, names in telling(over_stretch(central), unchanged).items() if names
        ],
        "central": _record(central, unchanged),
        "sensitivity": {},
    }
    for name, options in SENSITIVITY.items():
        refit = min((fit(start, **options) for start in STARTS), key=lambda f: f["cost"])
        result = run(**refit["constants"], **options)
        out["sensitivity"][name] = {"fit": _rounded(refit), **_record(result, unchanged)}
        print(name, refit, over_stretch(result), result["at_17.5_d"], flush=True)
    shipped = run(**SHIPPED, k_hyd=SHIPPED_K_HYD)
    out["shipped_constants"] = _record(shipped, unchanged)
    return out


def write(values):
    """Write the predictions, one line per time series."""
    text = json.dumps(values, indent=1)
    lines, series = [], None
    for line in text.splitlines():
        if series is not None:
            series += " " + line.strip()
            if line.strip().startswith("]"):
                lines.append(series)
                series = None
        elif line.endswith("["):
            series = line
        else:
            lines.append(line)
    PREDICTIONS.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    write(predictions())
