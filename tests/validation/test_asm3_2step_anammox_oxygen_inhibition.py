"""Validation: the oxygen inhibition of the shipped ``asm3_2step_anammox``
against the microaerobic batch Strous et al. (1997, Fig. 2) ran.

The same anammox sludge was run fully anaerobic (panel B), where nitrite fell
from 0.36 mM to zero in 6.3 h, and under 0.5 +/- 0.2 % of air saturation
(panel A), where no nitrite was consumed over 4.5 h. The anaerobic panel does
not depend on the oxygen inhibition, so the sludge's activity is fitted to it
(``mu_AMX`` carries the activity at a nominal biomass, which the paper does not
give); the microaerobic panel is then the model's prediction with the shipped
``K_O2_AMX_inh``.

That constant, 0.002 g O2/m3, is the 95 % profile upper limit of the
calibration check in ``test_asm3_2step_anammox_oxygen_calibration.py``, which
was fitted to both panels, so this case checks that the shipped value is
consistent with the data rather than predicting them independently. The former
default, 0.01 g O2/m3, removed 0.060 mM nitrite in panel A and fails it.

References
----------
Strous, M., van Gerven, E., Kuenen, J.G. & Jetten, M.S.M. (1997). Effects of
aerobic and microaerobic conditions on anaerobic ammonium-oxidizing (anammox)
sludge. Applied and Environmental Microbiology 63(6), 2446-2448.
"""

import pytest

import aquakin
from tests.validation.anammox_oxygen_reference import (
    FIG_2,
    PANEL_A_TOLERANCE,
    build_reactor,
    nitrite_removed,
    panel_data,
)

pytestmark = pytest.mark.validation

#: h: the last sample of each panel (Fig. 2).
PANEL_A_HOURS = FIG_2["A_microaerobic"][-1][0]
PANEL_B_HOURS = FIG_2["B_anaerobic"][-1][0]


def panel_b_activity(reactor):
    """The reactor's parameters with ``mu_AMX`` fitted to the anaerobic
    panel B alone (concentrated likelihood, no priors), where no oxygen is
    present."""
    C0, observations, times = panel_data(reactor.model, "B_anaerobic")
    fit = aquakin.calibrate(
        reactor,
        C0,
        observations,
        times,
        free_params=["mu_AMX"],
        observed_species=["SNO2", "SNH4"],
        loss="nll",
        sigma="estimate",
        priors=None,
        laplace=False,
    )
    return fit.params


@pytest.fixture(scope="module")
def assay():
    """The assay batch of the shipped model, and the shipped parameters with
    ``mu_AMX`` fitted to the anaerobic panel B alone."""
    reactor = build_reactor(aquakin.load_model("asm3_2step_anammox"))
    return reactor, panel_b_activity(reactor)


@pytest.mark.validates(
    "asm3_2step_anammox",
    source="Strous et al. 1997, Fig. 2",
    against="source_data",
    parameters="shipped",
)
def test_no_measurable_nitrite_is_removed_at_half_a_percent_air_saturation(assay):
    """With the activity of panel B, the shipped model removes less nitrite
    in panel A's 4.5 h than ``PANEL_A_TOLERANCE`` (twice the 0.01 mM a
    difference of two readings can show), as Strous et al. measured none,
    while the same activity consumes panel B's 0.35 mM of nitrite in 6.3 h to
    within that tolerance."""
    reactor, activity = assay
    removed_b = nitrite_removed(reactor, "B_anaerobic", activity, PANEL_B_HOURS)
    measured_b = FIG_2["B_anaerobic"][0][1] - FIG_2["B_anaerobic"][-1][1]
    assert removed_b == pytest.approx(measured_b, abs=PANEL_A_TOLERANCE)
    assert nitrite_removed(reactor, "A_microaerobic", activity, PANEL_A_HOURS) < PANEL_A_TOLERANCE
