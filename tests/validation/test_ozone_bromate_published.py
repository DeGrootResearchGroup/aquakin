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
FIGURE_10 = [
    (3.7, 16.0),
    (6.8, 53.0),
    (9.6, 89.0),
    (12.0, 116.0),
    (14.1, 137.0),
    (16.0, 158.0),
    (18.5, 179.0),
]

# OH scavenging rates (s-1) from the scavengers' published OH rate constants:
# Haag & Hoigne added an excess of scavenger, so any large rate stands for it;
# Figure 10 has 0.1 mM tert-butanol (6e8 M-1 s-1) and about 2.5 mM HCO3- (8.5e6).
SCAVENGED = 1.0e7
FIGURE_10_SCAVENGING = 1.0e-4 * 6.0e8 + 2.5e-3 * 8.5e6


@pytest.fixture(scope="module")
def model():
    return aquakin.load_model("ozone_bromate")


def _batch(model, C0, pH, scavenging, t_end, params=None):
    reactor = aquakin.BatchReactor(
        model, aquakin.SpatialConditions.uniform(pH=pH, OH_scavenging=scavenging)
    )
    t = jnp.linspace(0.0, t_end, 2001)
    sol = reactor.solve(jnp.asarray(C0), params=params, t_span=(0.0, t_end), t_eval=t)
    return np.asarray(t), np.asarray(sol.C).reshape(len(t), -1)


def _steady_state_k(model, pH, hobr_mM, br_mM, o3_mM, k_measured):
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


def test_steady_state_ozone_decay_matches_haag_hoigne_table_1(model):
    """Every row within 0.6-1.15 of the measured ``k_ss`` and the median within
    0.8-1.05. (The model gives 0.69-1.00, median 0.88. Without the O3 + OBr- ->
    Br- reduction it gave 0.15-0.48: ozone decayed five times too slowly.)"""
    # Bounds this wide are the data's: the paper gives k2 to +/- 20 % and the
    # measured k_ss scatter about that much between neighbouring pH values.
    ratios = np.array([_steady_state_k(model, *row) / row[-1] for row in TABLE_I])
    outside = [
        (row[0], round(float(r), 2))
        for row, r in zip(TABLE_I, ratios, strict=True)
        if not 0.6 <= r <= 1.15
    ]
    assert outside == [], f"(pH, model/measured) outside 0.6-1.15: {outside}"
    assert 0.8 <= np.median(ratios) <= 1.05


def test_bromate_against_ozone_exposure_matches_von_gunten_hoigne_figure_10(model):
    """Each point within 0.8-1.4 of the measured bromate, the median within
    0.9-1.3. (The model gives 1.11-1.35, median 1.21, at ``pKa_HOBr = 9``.)"""
    idx = {s: i for i, s in enumerate(model.species)}
    C0 = np.zeros(model.n_species)
    C0[idx["O3"]] = 2.0 / MW_O3 * 1e-3
    C0[idx["Br-"]] = 1.0 / MW_BR * 1e-3
    params = model.default_parameters().at[model.param_index["pKa_HOBr"]].set(9.0)
    t, C = _batch(model, C0, 8.0, FIGURE_10_SCAVENGING, t_end=3 * 3600.0, params=params)
    o3_mg = C[:, idx["O3"]] * MW_O3 * 1e3
    ct = np.concatenate([[0.0], np.cumsum(0.5 * (o3_mg[1:] + o3_mg[:-1]) * np.diff(t) / 60.0)])
    assert ct[-1] > FIGURE_10[-1][0], "the solve must reach the last measured exposure"

    exposure, measured = np.array(FIGURE_10).T
    modelled = np.interp(exposure, ct, C[:, idx["BrO3-"]] * MW_BRO3 * 1e6)
    # Bounds this wide are the data's: the points are read from a figure, the
    # first is near the paper's 5-25 ug/L bromate detection limit, and the paper
    # itself states +/- 20-30 % between measured and modelled bromate.
    ratios = modelled / measured
    outside = [
        (float(e), round(float(r), 2))
        for e, r in zip(exposure, ratios, strict=True)
        if not 0.8 <= r <= 1.4
    ]
    assert outside == [], f"(exposure, model/measured) outside 0.8-1.4: {outside}"
    assert 0.9 <= np.median(ratios) <= 1.3
