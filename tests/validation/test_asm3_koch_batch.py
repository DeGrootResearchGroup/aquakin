"""Validation: ``asm3`` with Koch et al.'s (2000) calibrated parameters
reproduces their batch respiration and denitrification rates.

Koch, Kühni, Gujer & Siegrist (2000) calibrated ASM3 on batch tests with Swiss
municipal sludge and published one parameter set (their Table 3, p. 3587, at
20 °C with exponential temperature coefficients). That set is applied here,
``k(T) = k(20 °C) exp(theta_T (T - 20))``, evaluated at each test's
temperature; the model then runs at its 20 °C reference so its own
correction is the identity. The shipped defaults are Gujer et al.'s (1999)
and are not expected to match.

Cases (the rate of electron-acceptor consumption by the heterotrophs):

- **Fig. 4** (p. 3583), two aerobic tests at 15 °C, sludge from the Tüffenwies
  pilot plant mixed 1:3 and 1:4 with unfiltered wastewater whose readily
  degradable COD is 30 and 75 g COD/m3 (Table 1, p. 3583, 20 November 1996,
  10:00 and 13:30, with the inert soluble COD given there). The oxygen
  uptake rate falls as the readily degradable substrate is stored, then
  tails off on hydrolysis and growth on the stores.
- **Fig. 5** (p. 3584), an anoxic test at 20 °C, Neugut sludge with
  ``X_H,ini`` = 700 g COD/m3, dosed at 0.021 d with soluble COD from primary
  sludge fermentation; the denitrification rate (g N/m3/d).

The paper does not publish everything a batch needs: the biomass of the Fig. 4
mixtures, the slowly degradable COD of each mixture and the dose of Fig. 5.
Koch et al. estimated them by fitting (p. 3581: the initial sludge
composition "was simultaneously estimated from the simulations"); so are they
here, by least squares against the measured rates, with every kinetic and
stoichiometric parameter held at Table 3. Two quantities are fitted per test
against 16-29 points, and the fit cannot move the storage plateau, the drop
time and the tail independently, so the shape is a test of the kinetics.
The fitted values agree with the paper's own simulation: its plotted
endogenous respiration implies about 310 and 210 g COD/m3 of heterotrophs in
the Fig. 4 mixtures (fitted 353 and 214), and its plotted storage rate in the
tail implies about 80 g COD/m3 of slowly degradable COD (fitted 108 and 113).

**Tolerance.** The measured rates scatter about the authors' own best-fit
curve, digitized from the same figure, by an RMS of 8.0 and 11.9 g O2/m3/d
(Fig. 4) and 52 g N/m3/d (Fig. 5), over the points where that curve could be
digitized (not on the steep drop, where a marker sits on a near-vertical
line). The model's RMS over the same points must be within 1.5 times that:
the factor allows for the figure-specific storage constants of the authors'
fits (11 and 13 /d against Table 3's 12) and the digitizing uncertainty
(about ±3 g O2/m3/d and ±4 g N/m3/d at 400 dpi). Koch's set gives 0.7-1.2
times the authors' scatter; the shipped Gujer defaults give 2.8-4.2 times
(fitting the same two quantities), with fitted biomass of 540-720 g COD/m3
in the Fig. 4 mixtures, more than the sludge could hold.

The respiration was measured with the sludge aerated (Fig. 4) or with nitrate
in excess (Fig. 5) and the concentrations of the acceptors are not reported:
they are held far above their half-saturation constants (the Monod terms
are 1), and the nitrifiers are left out (the figures show the heterotrophic
rate only).

Not validated here: Figs 1-3.

- Fig. 1 (endogenous decay over 7 d) has no published slowly degradable COD,
  and its scatter (±0.1 of the COD ratio) is as large as the signal.
- Fig. 2 (acetate, 15 °C) misses even with the parameters of its own caption
  (kSTO 5, which the paper gives for acetate): 1.73 and 1.68 times the
  authors' scatter. Table 3 gives 6.9 and 12.5 times; the shipped defaults
  4.9 and 11.5 times.
- Fig. 3 (fermentation products, 10 °C) misses with Table 3: the storage
  plateau is about 45 % above the measured one (with the shipped defaults,
  about 50 % below).

**Calibration checks (not validation).** For Figs 2 and 3 the module also
fits three kinetic parameters to the same data it is then judged on,
to show whether the model *can* match them. Such a fit validates nothing; it
separates a parametric miss from a structural one. The parameters are qSTO,
muH and KS: the identifiable triple (collinearity index below 15 in every case,
from ``aquakin.fisher_information`` and ``aquakin.identifiability`` over
qSTO, muH, KS, KSTO, bH_O2, YSTO_O2, YH_O2 and kH) that contains the storage
rate. Each is bounded by the range of the published 20 °C values (Gujer et
al. 1999 Table 3 to Koch et al. 2000 Table 3 and the Fig. 2-5 captions),
halved and doubled, and carried to the test's temperature with Koch's
theta_T = 0.07. ``aquakin.calibrate`` fits them with the unpublished dose
and slowly degradable COD, starting at the dose with no stored substrate (the
Fig. 2 sludge was aerated for hours beforehand); ``CALIBRATED`` records the
results:

- Fig. 2 left: qSTO alone reaches the data (1.10 times the authors' scatter),
  at 3.0 /d at 15 °C, which implies theta_T = 0.10 from the caption's
  5 /d at 20 °C, against the paper's 0.07.
- Fig. 2 right: the three together reach it (0.24 times), all inside their
  ranges; qSTO 3.5 /d implies theta_T = 0.073.
- Fig. 3: qSTO alone does not (1.69 times; it implies theta_T = 0.11), and
  the three reach it (0.76 times) only with muH on its lower bound. The miss
  is not parametric within the published ranges. It is not asserted.

The two Fig. 2 panels disagree on theta_T (0.10 and 0.073), so the
low-temperature storage rate alone does not explain both. Either a caption's
``X_H,ini`` or the unreported dissolved oxygen could do so.

About 2 minutes.

References
----------
Koch, G., Kühni, M., Gujer, W. & Siegrist, H. (2000). Calibration and
validation of activated sludge model no. 3 for Swiss municipal wastewater.
Water Research 34(14), 3580-3590. doi:10.1016/S0043-1354(00)00105-6
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import least_squares

import aquakin

pytestmark = pytest.mark.validation

#: Koch et al. (2000) Table 3 (p. 3587), "calculated values" column: the value
#: at 20 °C and the exponential temperature coefficient theta_T (1/°C), None
#: for a constant without one. bH,NO is the batch value (0.10; Table 3 gives
#: 0.15 for the full-scale plants). The nitrifier constants are not listed:
#: the batches here have no nitrifiers.
KOCH_TABLE_3 = {
    "kH": (9.0, 0.04),
    "KX": (1.0, None),
    "qSTO": (12.0, 0.07),
    "etaNOX": (0.5, None),
    "KO2": (0.2, None),
    "KNOX": (0.5, None),
    "KS": (10.0, None),
    "KSTO": (0.1, None),
    "muH": (3.0, 0.07),
    "KNH4": (0.01, None),
    "KALK": (1e-4, None),  # 0.1 mol/m3, in the model's kmol/m3
    "bH_O2": (0.3, 0.07),
    "bH_NOX": (0.1, 0.07),
    "bSTO_O2": (0.3, 0.07),
    "bSTO_NOX": (0.15, 0.07),
    "fXI": (0.2, None),
    "YSTO_O2": (0.8, None),
    "YSTO_NOX": (0.7, None),
    "YH_O2": (0.8, None),
    "YH_NOX": (0.65, None),
    "iN_XI": (0.04, None),
    "iN_XS": (0.03, None),
}

#: Measured rates, digitized from the figures at 400 dpi (marker centroids).
#: Fig. 4 left and right (p. 3583): oxygen uptake, g O2/m3/d, against d.
FIG4_DILUTED = [
    (0.0020, 470.1), (0.0062, 455.2), (0.0103, 412.5), (0.0153, 376.1),
    (0.0208, 315.1), (0.0263, 262.0), (0.0327, 247.3), (0.0396, 245.6),
    (0.0481, 238.7), (0.0558, 234.7), (0.0640, 236.0), (0.0736, 214.6),
    (0.0824, 225.5), (0.0924, 210.9), (0.1024, 217.0), (0.1157, 203.1),
]
FIG4_CONCENTRATED = [
    (0.0045, 396.2), (0.0083, 385.6), (0.0125, 387.6), (0.0169, 387.4),
    (0.0211, 381.8), (0.0293, 374.5), (0.0336, 373.3), (0.0422, 348.0),
    (0.0462, 346.2), (0.0507, 342.2), (0.0585, 323.4), (0.0628, 320.7),
    (0.0671, 303.9), (0.0756, 227.3), (0.0836, 219.5), (0.0960, 219.3),
    (0.1124, 205.1), (0.1206, 208.0),
]
#: Fig. 5 (p. 3584): denitrification, g N/m3/d, against d.
FIG5 = [
    (0.0016, 54.4), (0.0048, 55.8), (0.0119, 55.8), (0.0230, 530.1),
    (0.0262, 530.0), (0.0300, 538.6), (0.0332, 447.6), (0.0367, 465.6),
    (0.0398, 512.1), (0.0437, 474.3), (0.0471, 456.4), (0.0501, 405.5),
    (0.0540, 374.6), (0.0576, 446.7), (0.0660, 385.5), (0.0717, 380.9),
    (0.0748, 252.2), (0.0786, 411.6), (0.0817, 141.1), (0.0850, 160.3),
    (0.0888, 110.2), (0.0923, 178.9), (0.0957, 187.8), (0.1077, 150.5),
    (0.1146, 122.1), (0.1214, 108.1), (0.1281, 57.1), (0.1351, 82.7),
    (0.1420, 58.7),
]

#: Per test: its points, temperature (°C), acceptor, the known part of the
#: start, the pulse (time, d) if any, what is fitted (with its start value),
#: which points the authors' curve was digitized at (a time window), and the
#: authors' RMS there.
CASES = {
    # 1 part sludge to 3 of wastewater: 3/4 of its SS 30 and SI 20 (Table 1).
    "fig4_diluted": dict(
        data=FIG4_DILUTED, T=15.0, acceptor="SO2",
        known={"SS": 0.75 * 30.0, "SI": 0.75 * 20.0}, pulse=None,
        fitted={"XH": 300.0, "XS": 150.0}, window=(0.025, 1.0), authors_rms=8.0,
    ),
    # 1 to 4: 4/5 of its SS 75 and SI 35 (Table 1).
    "fig4_concentrated": dict(
        data=FIG4_CONCENTRATED, T=15.0, acceptor="SO2",
        known={"SS": 0.8 * 75.0, "SI": 0.8 * 35.0}, pulse=None,
        fitted={"XH": 300.0, "XS": 150.0}, window=(0.0, 1.0), authors_rms=11.9,
    ),
    # The steep drop (0.070-0.082 d) is left out of the fit and the RMS.
    "fig5": dict(
        data=FIG5, T=20.0, acceptor="SNOX",
        known={"XH": 700.0}, pulse=0.021,
        fitted={"dose": 150.0, "XS": 50.0}, window=(0.021, 1.0), authors_rms=52.0,
        steep=(0.070, 0.082),
    ),
}
#: The acceptors are held far above their half-saturation constants.
_EXCESS = 1e4


def koch_parameters(model, T, overrides=None):
    """Table 3 (with ``overrides``, in its form) at ``T`` °C, for a solve at
    the model's 20 °C reference."""
    table = {**KOCH_TABLE_3, **(overrides or {})}
    return model.parameter_values(
        {k: v * (math.exp(th * (T - 20.0)) if th else 1.0) for k, (v, th) in table.items()}
    )


def batch_start(model, case, fitted):
    """The batch's initial state: acceptor in excess, no nitrifiers."""
    zero = dict.fromkeys(model.species, 0.0)
    acceptor = {"SO2": _EXCESS} if case["acceptor"] == "SO2" else {"SO2": 0.0, "SNOX": _EXCESS}
    named = {**case["known"], **{k: v for k, v in fitted.items() if k != "dose"}}
    return model.concentrations({**zero, "SNH4": 20.0, "SALK": 0.005, **acceptor, **named})


def modelled_rates(model, reactor, params, case, fitted):
    """The modelled consumption rate of the case's acceptor at its points."""
    t = np.array([p[0] for p in case["data"]])
    i = model.species_index[case["acceptor"]]
    cond = reactor.conditions.fields
    uptake = jax.vmap(lambda c: -model.dCdt(c, params, cond, 0)[i])
    C0 = batch_start(model, case, fitted)
    tp = case["pulse"]
    if tp is None:
        sol = reactor.solve(C0, (0.0, float(t[-1])), jnp.asarray(np.r_[0.0, t]), params=params)
        return np.asarray(uptake(sol.C[1:]))
    pre, post = t[t < tp], t[t >= tp]
    before = reactor.solve(C0, (0.0, tp), jnp.asarray(np.r_[0.0, pre, tp]), params=params)
    dosed = before.C[-1].at[model.species_index["SS"]].add(fitted["dose"])
    after = reactor.solve(dosed, (tp, float(post[-1])), jnp.asarray(np.r_[tp, post]), params=params)
    return np.concatenate([np.asarray(uptake(before.C[1:-1])), np.asarray(uptake(after.C[1:]))])


def fit_unpublished_start(model, reactor, params, case):
    """Least-squares estimate of the unpublished start; the residuals at every
    point and the fitted values."""
    measured = np.array([p[1] for p in case["data"]])
    t = np.array([p[0] for p in case["data"]])
    lo, hi = case.get("steep", (2.0, 2.0))
    used = ~((t > lo) & (t < hi))
    names = list(case["fitted"])

    def residuals(x):
        return (modelled_rates(model, reactor, params, case, dict(zip(names, x, strict=True))) - measured)[used]

    fit = least_squares(
        residuals, x0=list(case["fitted"].values()), bounds=(0.0, 3000.0), diff_step=1e-3
    )
    fitted = dict(zip(names, fit.x, strict=True))
    return modelled_rates(model, reactor, params, case, fitted) - measured, fitted


def table_3_fit(model, name):
    """Case ``name`` run with Table 3 fixed at its temperature and the
    unpublished start fitted: the batch reactor, the residuals at the
    digitized points and the fitted start."""
    case = CASES[name]
    reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(1, T=293.15))
    residual, fitted = fit_unpublished_start(model, reactor, koch_parameters(model, case["T"]), case)
    return reactor, residual, fitted


@pytest.mark.validates(
    "asm3",
    source="Koch et al. 2000, Table 3 on Figs. 4 and 5",
    against="source_data",
    parameters="published",
)
@pytest.mark.parametrize("name", sorted(CASES))
def test_koch_table_3_reproduces_the_batch_within_the_authors_fit_scatter(asm3, name):
    """With Table 3 fixed and the unpublished start fitted, the RMS misfit over
    the points where the authors' curve was digitized is within 1.5 times the
    scatter of those points about the authors' own fit (module docstring)."""
    case = CASES[name]
    _, residual, fitted = table_3_fit(asm3, name)
    t = np.array([p[0] for p in case["data"]])
    lo, hi = case.get("steep", (2.0, 2.0))
    compared = (t >= case["window"][0]) & (t <= case["window"][1]) & ~((t > lo) & (t < hi))
    rms = float(np.sqrt(np.mean(residual[compared] ** 2)))
    assert rms <= 1.5 * case["authors_rms"], (rms, fitted)


# --- Calibration checks (not validation; module docstring) -----------------

#: Koch et al. (2000) Fig. 2 caption (p. 3582), the acetate set, in Table 3's
#: form; the rest of Table 3 is kept.
FIG2_CAPTION = {
    "YH_O2": (0.8, None),
    "YSTO_O2": (0.72, None),
    "KS": (4.0, None),
    "muH": (3.0, 0.07),
    "KSTO": (0.1, None),
    "qSTO": (5.0, 0.07),
}
#: Oxygen uptake, g O2/m3/d against d, digitized at 400 dpi as above.
#: Fig. 2 left and right (p. 3582): acetate at 0.053 and 0.081 d.
FIG2_LEFT = [
    (0.0073, 201.5), (0.0232, 195.6), (0.0531, 195.0), (0.0549, 998.7),
    (0.0551, 1196.2), (0.0578, 1250.2), (0.0593, 1344.4), (0.0642, 1395.0),
    (0.0683, 1430.0), (0.0846, 1429.0), (0.0901, 1429.0), (0.0917, 1256.6),
    (0.0927, 357.0), (0.0957, 332.0), (0.1096, 316.5), (0.1292, 312.5),
    (0.1505, 311.6), (0.1751, 310.2), (0.1979, 300.8),
]
FIG2_RIGHT = [
    (0.0083, 287.4), (0.0473, 270.4), (0.0787, 280.1), (0.0831, 805.6),
    (0.0846, 989.2), (0.0879, 1115.2), (0.0937, 1264.5), (0.1014, 1303.0),
    (0.1060, 1301.0), (0.1112, 1279.0), (0.1136, 716.5), (0.1170, 405.0),
    (0.1190, 380.0), (0.1258, 373.5), (0.1336, 341.0), (0.1499, 336.4),
    (0.1861, 316.3), (0.1959, 301.8), (0.2059, 293.0), (0.2248, 275.5),
    (0.2426, 264.4),
]
#: Fig. 3 (p. 3582): fermentation products at 0.042 d, 10 °C.
FIG3 = [
    (0.0275, 107.8), (0.0416, 97.2), (0.0465, 832.7), (0.0527, 840.3),
    (0.0615, 828.5), (0.0706, 793.9), (0.0810, 712.4), (0.0870, 526.3),
    (0.0894, 290.1), (0.0965, 210.8), (0.1114, 205.7), (0.1334, 197.5),
    (0.1555, 160.6), (0.1780, 153.3), (0.1964, 140.3), (0.2275, 140.7),
]

#: Per case: the data, temperature (°C), the published ``X_H,ini`` (g COD/m3,
#: the caption), the dose time (d), the parameter set it starts from, the
#: points left out (the rise and the drop, where the respirometer's response
#: and a near-vertical curve make the misfit a matter of timing, d), the
#: authors' RMS about their own curve over the points compared (read off the
#: figure, g O2/m3/d), the start of the fitted dose and (where the data need
#: it; a fit of it in the other two ends at zero) slowly degradable COD, and
#: the kinetic parameters fitted: the fewest of the identifiable triple
#: that reach the data, or all three where none does.
CALIBRATION_CASES = {
    "fig2_left": dict(
        data=FIG2_LEFT, T=15.0, XH=1300.0, pulse=0.053, base=FIG2_CAPTION,
        excluded=[(0.053, 0.060), (0.091, 0.097)], authors_rms=53.0,
        start={"SS": 155.0}, free=["qSTO"],
    ),
    "fig2_right": dict(
        data=FIG2_RIGHT, T=15.0, XH=1100.0, pulse=0.081, base=FIG2_CAPTION,
        excluded=[(0.081, 0.095), (0.112, 0.120)], authors_rms=15.5,
        start={"SS": 120.0, "XS": 14.0}, free=["qSTO", "muH", "KS"],
    ),
    "fig3": dict(
        data=FIG3, T=10.0, XH=880.0, pulse=0.042, base={},
        excluded=[(0.042, 0.044), (0.085, 0.092)], authors_rms=22.1,
        start={"SS": 130.0}, free=["qSTO", "muH", "KS"],
    ),
}
#: The range of the published 20 °C values (Gujer et al. 1999 Table 3, Koch
#: et al. 2000 Table 3 and the Fig. 2-5 captions: qSTO 5-13 /d, muH 2-3 /d,
#: KS 2-10 g COD/m3), halved and doubled.
PUBLISHED_RANGE_20C = {"qSTO": (2.5, 26.0), "muH": (1.0, 6.0), "KS": (1.0, 20.0)}
#: What ``calibration_check`` gives (value, Laplace standard deviation; the
#: posterior is the Gaussian likelihood with the authors' RMS as sigma), and
#: its RMS against the compared points as a multiple of the authors'.
CALIBRATED = {
    "fig2_left": {"qSTO": (3.005, 0.086), "rms_ratio": 1.10},
    "fig2_right": {"qSTO": (3.479, 0.095), "muH": (1.113, 0.087), "KS": (3.688, 0.971), "rms_ratio": 0.24},
    "fig3": {"qSTO": (4.294, 0.104), "muH": (0.497, None), "KS": (9.321, 1.615), "rms_ratio": 0.76},
}


def calibration_bounds(T):
    """``PUBLISHED_RANGE_20C`` carried to ``T`` °C with Koch's theta_T (0.07
    for qSTO and muH; KS has none)."""
    f = math.exp(0.07 * (T - 20.0))
    return {k: (lo * f, hi * f) if k != "KS" else (lo, hi) for k, (lo, hi) in PUBLISHED_RANGE_20C.items()}


def calibration_check(model, name):
    """Fit the case's kinetic parameters, its dose and slowly degradable COD
    with ``aquakin.calibrate``, from the dose on; the result and the RMS
    against the compared points."""
    case = CALIBRATION_CASES[name]
    cond = aquakin.SpatialConditions.uniform(1, T=293.15)
    reactor = aquakin.BatchReactor(model, cond)
    i = model.species_index["SO2"]
    t = np.array([p[0] for p in case["data"]])
    y = np.array([p[1] for p in case["data"]])
    keep = t > case["pulse"]
    for lo, hi in case["excluded"]:
        keep &= ~((t > lo) & (t < hi))
    t_obs, y_obs = t[keep] - case["pulse"], y[keep]

    def uptake(C, params):
        return -model.dCdt(C, params, cond.fields, 0)[i]

    zero = dict.fromkeys(model.species, 0.0)
    C0 = model.concentrations(
        {**zero, "SO2": _EXCESS, "SNH4": 20.0, "SALK": 0.005, "XH": case["XH"], **case["start"]}
    )
    result = aquakin.calibrate(
        reactor, C0, jnp.asarray(y_obs), jnp.asarray(t_obs), case["free"],
        observation_fn=uptake,
        initial_params=koch_parameters(model, case["T"], case["base"]),
        priors=None, loss="nll", sigma=case["authors_rms"],
        laplace=aquakin.LaplaceConfig(method="gauss_newton"),
        free_ic=aquakin.FreeICConfig(species=list(case["start"]), bounds=(1.0, 1000.0)),
        optimizer=aquakin.OptimizerConfig(bounds=calibration_bounds(case["T"]), n_starts=4),
    )
    modelled = fitted_uptake(model, result, t_obs)
    return result, float(np.sqrt(np.mean((modelled - y_obs) ** 2)))


def fitted_uptake(model, result, t):
    """The oxygen uptake rate of a ``calibration_check`` fit at ``t``, d after
    the dose."""
    cond = aquakin.SpatialConditions.uniform(1, T=293.15)
    reactor = aquakin.BatchReactor(model, cond)
    i = model.species_index["SO2"]
    sol = reactor.solve(result.C0_fitted[0], (0.0, float(t[-1])), jnp.asarray(np.r_[0.0, t]), params=result.params)
    return np.asarray(jax.vmap(lambda c: -model.dCdt(c, result.params, cond.fields, 0)[i])(sol.C[1:]))


@pytest.mark.parametrize("name", ["fig2_left", "fig2_right"])
def test_calibration_check_reaches_the_acetate_batch_with_parameters_in_range(asm3, name):
    """A calibration check, not a validation: the fitted model's RMS is within
    1.5 times the authors' scatter (as for the validation cases) with no
    kinetic parameter on a bound of its published range."""
    result, rms = calibration_check(asm3, name)
    assert rms <= 1.5 * CALIBRATION_CASES[name]["authors_rms"], rms
    assert not set(result.at_bound) & set(CALIBRATION_CASES[name]["free"]), result.at_bound
