"""Validation: the shipped ``ozone_bromate`` model against published measurements.

Two data sets, both from experiments in which OH radicals were scavenged, so the
molecular ozone reactions dominate:

1. **Ozone decay in bromide / hypobromite solutions** (Haag & Hoigne 1983,
   Table I). Ozone added to a Br- or HOBr solution reacts with Br- to OBr-, and
   OBr- either goes on towards bromate or is reduced back to Br-. Once Br- and
   OBr- have come to a steady state, ozone decays first order with
   ``-d ln[O3]/dt = k_ss [Br_T]``, where ``[Br_T]`` is the total bromine. The
   table reports the measured ``k_ss`` at pH 5.2-8.5. ``k_ss`` is set mostly by
   the O3 + OBr- -> Br- reduction, so this table is what tests that reaction.
   The values are transcribed from the table, not read from a figure.

2. **Bromate formation against ozone exposure** (von Gunten & Hoigne 1994,
   Figure 10, circles): pH 8, 1 mg/L Br-, 2.5 mM carbonate, 0.1 mM tert-butanol,
   a single 2 mg/L ozone dose. Every bromine reaction of the model is first
   order in ozone (the OH concentration is itself proportional to ozone at a
   fixed scavenging rate), so bromate as a function of the ozone exposure
   ``ct = integral [O3] dt`` does not depend on how ozone decays, and a batch
   solve reproduces it. The points were read from the published figure, to
   about +/- 3 ug/L.

The HOBr pKa depends on ionic strength. Haag & Hoigne calibrated 8.76 in their
0.02-0.15 M phosphate buffers, which the model's default of 8.8 follows; von
Gunten & Hoigne found 9 fits their 1-4 mM waters, so the second test passes
``pKa_HOBr = 9`` for that experiment, as the paper does.

References
----------
Haag, W.R. & Hoigne, J. (1983). Ozonation of bromide-containing waters:
kinetics of formation of hypobromous acid and bromate. Environ. Sci. Technol.
17(5), 261-267.
von Gunten, U. & Hoigne, J. (1994). Bromate formation during ozonation of
bromide-containing waters: interaction of ozone and hydroxyl radical reactions.
Environ. Sci. Technol. 28(7), 1234-1242.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin

pytestmark = pytest.mark.validation

MW_O3 = 48.0  # g/mol
MW_BR = 79.904
MW_BRO3 = 127.90

# Haag & Hoigne (1983), Table I, 20 degC: (pH, [HOBr_tot]0 mM, [Br-]0 mM,
# [O3]0 mM, measured k_ss M-1 s-1). Each row starts from either HOBr or Br-.
TABLE_I = [
    (5.2, 13.5, None, 0.33, 0.24),
    (5.5, 4.4, None, 0.41, 0.57),
    (5.7, 5.0, None, 0.41, 0.89),
    (6.0, 4.8, None, 0.25, 1.6),
    (6.2, 7.4, None, 0.31, 2.8),
    (6.7, 7.2, None, 0.26, 8.2),
    (7.0, None, 0.10, 0.16, 14.0),
    (7.0, 0.31, None, 0.24, 14.0),
    (7.3, None, 0.21, 0.32, 32.0),
    (7.4, None, 0.21, 0.33, 44.0),
    (7.6, None, 0.21, 0.31, 60.0),
    (7.9, None, 0.21, 0.36, 79.0),
    (8.1, None, 0.21, 0.29, 110.0),
    (8.2, None, 0.21, 0.23, 140.0),
    (8.4, None, 0.21, 0.29, 170.0),
    (8.4, 0.15, None, 0.16, 160.0),
    (8.5, None, 0.14, 0.21, 170.0),
]

# von Gunten & Hoigne (1994), Figure 10, circles: (ozone exposure mg/L min,
# bromate ug/L).
FIGURE_10 = [(3.7, 16.0), (6.8, 53.0), (9.6, 89.0), (12.0, 116.0), (14.1, 137.0), (16.0, 158.0), (18.5, 179.0)]

# OH scavenging rates (s-1) from the scavengers' published OH rate constants:
# Haag & Hoigne added an excess of scavenger, so any large rate stands for it;
# Figure 10 has 0.1 mM tert-butanol (6e8 M-1 s-1) and about 2.5 mM HCO3- (8.5e6).
SCAVENGED = 1.0e7
FIGURE_10_SCAVENGING = 1.0e-4 * 6.0e8 + 2.5e-3 * 8.5e6

# von Gunten & Hoigne (1994), Figure 10, squares (p. 1239): the circles' run
# without tert-butanol, so the OH radicals reach bromine. (Ozone exposure
# mg/L min, bromate ug/L), read to about +/- 0.1 mg/L min and +/- 4 ug/L.
FIGURE_10_SQUARES = [(3.64, 34.3), (6.65, 87.2), (9.27, 136.2), (11.58, 175.9), (13.72, 214.2), (15.59, 235.6), (18.09, 276.0)]  # fmt: skip
# The 2.5 mM HCO3- is then the only scavenger: as a pure OH sink when the
# carbonate radicals are off, as the carbonate total C_T when they are on.
SQUARES_SCAVENGING = 2.5e-3 * 8.5e6
CARBONATE_TOTAL = 2.5e-3


@pytest.fixture(scope="module")
def model():
    return aquakin.load_model("ozone_bromate")


def _batch(model, C0, pH, scavenging, t_end, params=None):
    reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(pH=pH, OH_scavenging=scavenging))
    t = jnp.linspace(0.0, t_end, 2001)
    sol = reactor.solve(jnp.asarray(C0), params=params, t_span=(0.0, t_end), t_eval=t)
    return np.asarray(t), np.asarray(sol.C).reshape(len(t), -1)


def steady_state_k(model, pH, hobr_mM, br_mM, o3_mM, k_measured):
    """The model's ``k_ss``: the slope of ``-ln[O3]`` over the stretch where
    ozone has fallen from half to a twentieth of its start (by then Br- and OBr-
    have reached their steady state), divided by the total bromine."""
    idx = {s: i for i, s in enumerate(model.species)}
    C0 = np.zeros(model.n_species)
    C0[idx["O3"]] = o3_mM * 1e-3
    C0[idx["HOBr" if hobr_mM else "Br-"]] = (hobr_mM or br_mM) * 1e-3
    br_total = (hobr_mM or br_mM) * 1e-3
    # Long enough to deplete ozone at the measured rate; the window below picks
    # the steady-state stretch whatever the model's own rate.
    t, C = _batch(model, C0, pH, SCAVENGED, t_end=20.0 / (k_measured * br_total))
    o3 = C[:, idx["O3"]]
    window = (o3 < 0.5 * o3[0]) & (o3 > 0.05 * o3[0])
    assert window.sum() >= 20, "too few points in the steady-state window"
    slope = np.polyfit(t[window], np.log(o3[window]), 1)[0]
    return -slope / br_total


@pytest.mark.validates(
    "ozone_bromate",
    source="Haag & Hoigne 1983, Table 1",
    against="source_data",
    parameters="published",
)
def test_steady_state_ozone_decay_matches_haag_hoigne_table_1(model):
    """Every row within 0.6-1.15 of the measured ``k_ss`` and the median within
    0.8-1.05. (The model gives 0.69-1.01, median 0.86: a general under-prediction,
    deepest at pH 5.5-6.7 (0.69-0.76 there, 0.84 at pH 6.0), the range of the
    Figure 4 run below. Without the O3 + OBr- -> Br- reduction it gave
    0.15-0.48: ozone decayed five times too slowly.)"""
    # Bounds this wide are the data's: the paper gives k2 to +/- 20 % and the
    # measured k_ss scatter about that much between neighbouring pH values.
    ratios = np.array([steady_state_k(model, *row) / row[-1] for row in TABLE_I])
    outside = [(row[0], round(float(r), 2)) for row, r in zip(TABLE_I, ratios, strict=True) if not 0.6 <= r <= 1.15]
    assert outside == [], f"(pH, model/measured) outside 0.6-1.15: {outside}"
    assert 0.8 <= np.median(ratios) <= 1.05


def figure_10_bromate(model, scavenging, overrides=None, carbonate=0.0):
    """Ozone exposure (mg/L min) and bromate (ug/L) along a 3 h batch run of
    von Gunten & Hoigne (1994), Figure 10: pH 8, 1 mg/L Br-, 2 mg/L ozone,
    ``pKa_HOBr = 9`` as the paper uses, and ``overrides`` on the shipped
    parameters. ``carbonate`` (mol/L) is the carbonate total ``C_T``; at its
    default of zero the carbonate radicals are off, and any carbonate is a
    pure OH sink inside ``scavenging``."""
    idx = model.species_index
    C0 = np.zeros(model.n_species)
    C0[idx["O3"]] = 2.0 / MW_O3 * 1e-3
    C0[idx["Br-"]] = 1.0 / MW_BR * 1e-3
    C0[idx["C_T"]] = carbonate
    params = model.parameter_values({"pKa_HOBr": 9.0, **(overrides or {})})
    t, C = _batch(model, C0, 8.0, scavenging, t_end=3 * 3600.0, params=params)
    o3_mg = C[:, idx["O3"]] * MW_O3 * 1e3
    ct = np.concatenate([[0.0], np.cumsum(0.5 * (o3_mg[1:] + o3_mg[:-1]) * np.diff(t) / 60.0)])
    return t, ct, C[:, idx["BrO3-"]] * MW_BRO3 * 1e6


def figure_10_ratios(model, data, scavenging, overrides=None, carbonate=0.0):
    """Modelled/measured bromate at each (exposure, bromate) point of ``data``."""
    _, ct, bromate = figure_10_bromate(model, scavenging, overrides, carbonate)
    assert ct[-1] > data[-1][0], "the solve must reach the last measured exposure"
    exposure, measured = np.array(data).T
    return np.interp(exposure, ct, bromate) / measured


@pytest.mark.validates(
    "ozone_bromate",
    source="von Gunten & Hoigne 1994, Fig. 10",
    against="source_data",
    parameters="published",
)
def test_bromate_against_ozone_exposure_matches_von_gunten_hoigne_figure_10(model):
    """Each point within 0.8-1.4 of the measured bromate, the median within
    0.9-1.3. (The model gives 1.10-1.34, median 1.20, at ``pKa_HOBr = 9``.)

    The carbonate is lumped into the OH scavenging here, with ``C_T`` at zero,
    so the carbonate radicals are off. Given as ``C_T`` instead, they raise the
    bromate to 1.32-1.85 of measured (median 1.40), the lowest point (16 ug/L,
    near the paper's detection limit) and the last two above the bound. The likely cause is the
    superoxide the tert-butanol's peroxyl radicals make, which consumes
    carbonate radicals and reduces HOBr; the model has neither reaction."""
    _, ct, bromate = figure_10_bromate(model, FIGURE_10_SCAVENGING)
    assert ct[-1] > FIGURE_10[-1][0], "the solve must reach the last measured exposure"

    exposure, measured = np.array(FIGURE_10).T
    # Bounds this wide are the data's: the points are read from a figure, the
    # first is near the paper's 5-25 ug/L bromate detection limit, and the paper
    # itself states +/- 20-30 % between measured and modelled bromate.
    ratios = np.interp(exposure, ct, bromate) / measured
    outside = [(float(e), round(float(r), 2)) for e, r in zip(exposure, ratios, strict=True) if not 0.8 <= r <= 1.4]
    assert outside == [], f"(exposure, model/measured) outside 0.8-1.4: {outside}"
    assert 0.9 <= np.median(ratios) <= 1.3


@pytest.mark.validates(
    "ozone_bromate",
    source="von Gunten & Hoigne 1994, Fig. 10 (squares)",
    against="source_data",
    parameters="published",
)
def test_bromate_with_oh_radicals_matches_von_gunten_hoigne_figure_10_squares(model):
    """Without tert-butanol the OH radicals reach bromine, directly and through
    the carbonate radicals they make from the 2.5 mM carbonate (given as
    ``C_T``, with no other OH scavenger). Each point within 0.8-1.4 of the
    measured bromate and the median within 0.9-1.3, the bounds of the circles.
    (The model gives 1.11-1.27, median 1.15. With the carbonate radicals off,
    the carbonate a pure OH sink, it gives 0.73-0.94.)"""
    _, ct, bromate = figure_10_bromate(model, 0.0, carbonate=CARBONATE_TOTAL)
    assert ct[-1] > FIGURE_10_SQUARES[-1][0], "the solve must reach the last measured exposure"
    exposure, measured = np.array(FIGURE_10_SQUARES).T
    # The circles' bounds, for the same reasons: read from the same figure, the
    # paper's +/- 20-30 % between measured and modelled bromate.
    ratios = np.interp(exposure, ct, bromate) / measured
    outside = [(float(e), round(float(r), 2)) for e, r in zip(exposure, ratios, strict=True) if not 0.8 <= r <= 1.4]
    assert outside == [], f"(exposure, model/measured) outside 0.8-1.4: {outside}"
    assert 0.9 <= np.median(ratios) <= 1.3


# ---------------------------------------------------------------------------
# Calibration checks. These fit the data they are judged on, so they are not
# validation: they ask whether any parameter set within the literature ranges
# can reproduce a run the shipped model misses, which tells a wrong value (a
# fit inside the ranges reaches the data) from a missing process (it reaches
# the data only with a parameter on its bound, or not at all).
# ---------------------------------------------------------------------------

# Ranges for the OH-pathway constants: twice either side of the values the
# paper tabulates (Table 2: OH + HOBr 2e9, OH + OBr- 4.5e9), OH + Br- from a
# tenth of the 1.1e9 of its net oxidation to Br (Pinkernell & von Gunten 2001,
# Table 1, reaction 5) to the 1.1e10 of its adduct (Buxton et al. 1988), and for
# k_dec the paper's 1.5e-4 s-1 O3 conversion at pH 8 (p. 1239) read as OH
# formed, at a 50 % or 100 % OH yield: 0.75e-4 to 1.5e-4 s-1. The decay
# initiates at k_dec [OH-] = k_dec 1e-6 s-1 and forms 2 OH per initiation
# (#1756), so OH forms at 2 k_dec 1e-6 s-1 and k_dec is 37.5 to 75. Read as
# ozone lost instead (3 per initiation), the 1.5e-4 gives k_dec = 50, inside
# the range.
OH_PATHWAY_BOUNDS = {
    "OH_Br_oxidation.k_OH_Br": (1.1e8, 1.1e10),
    "OH_HOBr_to_bromate.k_OH_HOBr": (1.0e9, 4.0e9),
    "OH_HOBr_to_bromate.k_OH_OBr": (2.25e9, 9.0e9),
    "O3_decay_OH.k_dec": (37.5, 75.0),
}
# The circles' bounds, applied to the squares.
FIGURE_10_RATIO_RANGE, FIGURE_10_MEDIAN_RANGE = (0.8, 1.4), (0.9, 1.3)

# Haag & Hoigne (1983), Figure 4 (p. 264): ozone added to an HOBr solution at
# pH 6.5. (Time min, uM), read to +/- 0.3 min and +/- 1 uM. Ozone starts at
# about 390 uM (the figure's curve); HOBr at about 290 uM (the first two
# points extrapolated back); OH radicals scavenged (p. 262).
HAAG_FIGURE_4_BROMATE = [(2.3, 7.8), (4.3, 12.2), (7.3, 18.0), (10.9, 27.4), (16.1, 28.8), (21.3, 32.8), (30.2, 35.5), (41.4, 35.6), (50.4, 36.3), (60.3, 35.5), (74.2, 35.2)]  # fmt: skip
HAAG_FIGURE_4_HOBR = [(1.7, 285.4), (3.4, 274.2), (8.2, 259.6), (11.7, 253.3), (17.2, 244.3), (22.0, 243.4), (31.0, 242.0), (41.0, 239.6), (51.1, 238.6), (75.1, 235.8)]  # fmt: skip
HAAG_FIGURE_4_START = {"O3": 390e-6, "HOBr": 290e-6}
# The spread of Haag & Hoigne's own k2 (the model's k_red) over Table I.
K_RED_RANGE = (280.0, 430.0)
# Haag & Hoigne give k3 (the model's k2) as 100 +/- 20 (p. 264), so bromate
# from this run carries +/- 20 %.
HAAG_BROMATE_TOLERANCE = 0.2


def _times_at_exposure(model, exposures, overrides):
    """The times (s) at which the squares' run reaches each ozone exposure."""
    t, ct, _ = figure_10_bromate(model, SQUARES_SCAVENGING, overrides)
    return np.interp(exposures, ct, t)


def calibrate_squares(model):
    """Fit the four OH-pathway constants within ``OH_PATHWAY_BOUNDS`` to the
    squares. Bromate is fitted at the times the run reaches each measured
    exposure; ``k_dec`` moves those times a little, so they are recomputed at
    the fitted values and the fit repeated once. Returns the fit and the
    fitted modelled/measured ratios."""
    exposure, measured = np.array(FIGURE_10_SQUARES).T
    idx = model.species_index
    C0 = np.zeros(model.n_species)
    C0[idx["O3"]] = 2.0 / MW_O3 * 1e-3
    C0[idx["Br-"]] = 1.0 / MW_BR * 1e-3
    reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(pH=8.0, OH_scavenging=SQUARES_SCAVENGING))
    free = list(OH_PATHWAY_BOUNDS)
    overrides = {}
    for _ in range(2):
        times = _times_at_exposure(model, exposure, overrides)
        result = aquakin.calibrate(
            reactor,
            jnp.asarray(C0),
            jnp.asarray(measured[:, None] / MW_BRO3 * 1e-6),
            jnp.asarray(times),
            free,
            initial_params=model.parameter_values({"pKa_HOBr": 9.0, **overrides}),
            observed_species=["BrO3-"],
            transforms=dict.fromkeys(free, "positive_log"),
            loss="mse",
            priors=None,
            optimizer=aquakin.OptimizerConfig(bounds=OH_PATHWAY_BOUNDS, n_starts=4, seed=1),
            laplace=False,
        )
        overrides = dict(result.params_named)
    return result, figure_10_ratios(model, FIGURE_10_SQUARES, SQUARES_SCAVENGING, overrides)


def test_calibration_check_squares_miss_with_every_oh_constant_at_its_upper_bound(model):
    """With the carbonate radicals off (the carbonate a pure OH sink) and all
    four OH-pathway constants at the top of their ranges, the squares still
    miss the circles' bounds (0.72-1.01, median 0.89): the OH pathway cannot be
    made strong enough by its constants alone. (The shipped values give
    0.73-0.94, median 0.84.) With the carbonate radicals the squares pass (the
    validation test above). This holds for the shipped OH + Br- -> HOBr step,
    which does not balance in electrons, so it is not by itself evidence for
    the radicals (issue #1801). That is the paper's Figure 11 (p. 1239), where
    carbonate restores the bromate an OH scavenger removed at pH 10.2."""
    top = {name: high for name, (_, high) in OH_PATHWAY_BOUNDS.items()}
    ratios = figure_10_ratios(model, FIGURE_10_SQUARES, SQUARES_SCAVENGING, top)
    low, _ = FIGURE_10_RATIO_RANGE
    assert np.median(ratios) < FIGURE_10_MEDIAN_RANGE[0] or ratios.min() < low


def test_calibration_check_squares_reach_the_data_only_with_k_oh_br_on_its_lower_bound(model):
    """With the carbonate radicals off, the bounded fit reaches the squares
    (0.87-1.05) only by setting the OH + Br- oxidation to its lower bound, a
    tenth of its literature value, and k_dec to its upper bound: without them
    the miss is structural, not a wrong value (issue #1656). The missing part
    can be the carbonate radicals or the bromide step's own fault (issue
    #1801). Should the remaining OH pathway change, this fails and the verdict
    needs revisiting."""
    result, ratios = calibrate_squares(model)
    low, high = FIGURE_10_RATIO_RANGE
    assert low <= ratios.min() and ratios.max() <= high, f"fitted model/measured {np.round(ratios, 2)}"
    assert FIGURE_10_MEDIAN_RANGE[0] <= np.median(ratios) <= FIGURE_10_MEDIAN_RANGE[1]
    assert result.at_bound.get("OH_Br_oxidation.k_OH_Br") == "lower", result.at_bound


def haag_figure_4(model, overrides=None):
    """Bromate and HOBr (uM) at the sampling times of Haag & Hoigne (1983),
    Figure 4, with ``overrides`` on the shipped parameters."""
    idx = model.species_index
    C0 = np.zeros(model.n_species)
    for species, value in HAAG_FIGURE_4_START.items():
        C0[idx[species]] = value
    params = model.parameter_values(overrides or {})
    out = []
    for data, species in ((HAAG_FIGURE_4_BROMATE, "BrO3-"), (HAAG_FIGURE_4_HOBR, "HOBr")):
        times = np.array(data)[:, 0] * 60.0
        reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(pH=6.5, OH_scavenging=SCAVENGED))
        sol = reactor.solve(jnp.asarray(C0), params=params, t_span=(0.0, times[-1]), t_eval=jnp.asarray(times))
        out.append(np.asarray(sol.C).reshape(len(times), -1)[:, idx[species]] * 1e6)
    return tuple(out)


def calibrate_haag_k_red(model):
    """Fit ``k_red`` within ``K_RED_RANGE`` to the Figure 4 bromate, with k2
    at Haag & Hoigne's 100. (Bromate pins only the ratio of k2 to k_red: a
    joint fit puts k_red on a bound and leaves k2 free along the ratio.)"""
    idx = model.species_index
    C0 = np.zeros(model.n_species)
    for species, value in HAAG_FIGURE_4_START.items():
        C0[idx[species]] = value
    times, bromate = np.array(HAAG_FIGURE_4_BROMATE).T
    reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(pH=6.5, OH_scavenging=SCAVENGED))
    name = "O3_OBr_reduction.k_red"
    return aquakin.calibrate(
        reactor,
        jnp.asarray(C0),
        jnp.asarray(bromate[:, None] * 1e-6),
        jnp.asarray(times * 60.0),
        [name],
        observed_species=["BrO3-"],
        transforms={name: "positive_log"},
        loss="mse",
        priors=None,
        optimizer=aquakin.OptimizerConfig(bounds={name: K_RED_RANGE}, n_starts=4, seed=1),
        laplace=False,
    )


def test_calibration_check_haag_figure_4_bromate_needs_k_red_at_the_top_of_table_1(model):
    """The fitted k_red brings every bromate point within +/- 20 % (0.83-1.05)
    only at the top of Haag & Hoigne's own Table I spread (above 400 of
    280-430; with the bound opened to 100-1000 and a 1 uM reading error,
    429 +/- 7). The shipped 330 gives 0.89-1.28. The fitted run then holds 10-14
    uM more HOBr than measured: the measured run loses about 17 uM more HOBr
    than its bromate accounts for, so no set fits both, and the miss is a
    finding about the data's bromine balance rather than a parameter value."""
    result = calibrate_haag_k_red(model)
    k_red = result.params_named["O3_OBr_reduction.k_red"]
    assert 400.0 < k_red <= K_RED_RANGE[1], f"fitted k_red {k_red:.0f}"
    bromate, _ = haag_figure_4(model, {"O3_OBr_reduction.k_red": k_red})
    ratios = bromate / np.array(HAAG_FIGURE_4_BROMATE)[:, 1]
    assert np.all(np.abs(ratios - 1.0) <= HAAG_BROMATE_TOLERANCE), f"fitted model/measured {np.round(ratios, 2)}"
