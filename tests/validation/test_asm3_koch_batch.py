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

Not here: Figs 1-3. Fig. 1 (endogenous decay over 7 d) has no published
slowly degradable COD and a scatter (±0.1 of the COD ratio) as large as the
signal. Fig. 2 is on acetate, for which the paper itself says Table 3's
storage constant is about twice too high. At 10 °C (Fig. 3) the Table 3 set
gives a storage plateau about 45 % above the measured one; that is reported
on issue #1630, not tested here.

About 30 seconds.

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


def _koch_parameters(model, T):
    """Table 3 at ``T`` °C, for a solve at the model's 20 °C reference."""
    return model.parameter_values(
        {k: v * (math.exp(th * (T - 20.0)) if th else 1.0) for k, (v, th) in KOCH_TABLE_3.items()}
    )


def _start(model, case, fitted):
    """The batch's initial state: acceptor in excess, no nitrifiers."""
    zero = dict.fromkeys(model.species, 0.0)
    acceptor = {"SO2": _EXCESS} if case["acceptor"] == "SO2" else {"SO2": 0.0, "SNOX": _EXCESS}
    named = {**case["known"], **{k: v for k, v in fitted.items() if k != "dose"}}
    return model.concentrations({**zero, "SNH4": 20.0, "SALK": 0.005, **acceptor, **named})


def _rates(model, reactor, params, case, fitted):
    """The modelled consumption rate of the case's acceptor at its points."""
    t = np.array([p[0] for p in case["data"]])
    i = model.species_index[case["acceptor"]]
    cond = reactor.conditions.fields
    uptake = jax.vmap(lambda c: -model.dCdt(c, params, cond, 0)[i])
    C0 = _start(model, case, fitted)
    tp = case["pulse"]
    if tp is None:
        sol = reactor.solve(C0, (0.0, float(t[-1])), jnp.asarray(np.r_[0.0, t]), params=params)
        return np.asarray(uptake(sol.C[1:]))
    pre, post = t[t < tp], t[t >= tp]
    before = reactor.solve(C0, (0.0, tp), jnp.asarray(np.r_[0.0, pre, tp]), params=params)
    dosed = before.C[-1].at[model.species_index["SS"]].add(fitted["dose"])
    after = reactor.solve(dosed, (tp, float(post[-1])), jnp.asarray(np.r_[tp, post]), params=params)
    return np.concatenate([np.asarray(uptake(before.C[1:-1])), np.asarray(uptake(after.C[1:]))])


def _fit(model, reactor, params, case):
    """Least-squares estimate of the unpublished start; the residuals at every
    point and the fitted values."""
    measured = np.array([p[1] for p in case["data"]])
    t = np.array([p[0] for p in case["data"]])
    lo, hi = case.get("steep", (2.0, 2.0))
    used = ~((t > lo) & (t < hi))
    names = list(case["fitted"])

    def residuals(x):
        return (_rates(model, reactor, params, case, dict(zip(names, x, strict=True))) - measured)[used]

    fit = least_squares(
        residuals, x0=list(case["fitted"].values()), bounds=(0.0, 3000.0), diff_step=1e-3
    )
    fitted = dict(zip(names, fit.x, strict=True))
    return _rates(model, reactor, params, case, fitted) - measured, fitted


@pytest.mark.parametrize("name", sorted(CASES))
def test_koch_table_3_reproduces_the_batch_within_the_authors_fit_scatter(asm3, name):
    """With Table 3 fixed and the unpublished start fitted, the RMS misfit over
    the points where the authors' curve was digitized is within 1.5 times the
    scatter of those points about the authors' own fit (module docstring)."""
    case = CASES[name]
    reactor = aquakin.BatchReactor(asm3, aquakin.SpatialConditions.uniform(1, T=293.15))
    residual, fitted = _fit(asm3, reactor, _koch_parameters(asm3, case["T"]), case)
    t = np.array([p[0] for p in case["data"]])
    lo, hi = case.get("steep", (2.0, 2.0))
    compared = (t >= case["window"][0]) & (t <= case["window"][1]) & ~((t > lo) & (t < hi))
    rms = float(np.sqrt(np.mean(residual[compared] ** 2)))
    assert rms <= 1.5 * case["authors_rms"], (rms, fitted)
