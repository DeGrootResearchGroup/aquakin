"""Calibration check (not a validation): can ``asm3_2step_anammox`` reproduce
the oxygen inhibition Strous et al. (1997) measured, and with what inhibition
constant?

Strous et al. (1997, Fig. 2, p. 2447) ran anammox sludge at 32 degC in two
consecutive experiments: under 0.5 +/- 0.2 % of air saturation (panel A),
where neither ammonium nor nitrite was consumed over 4.5 h, and fully anaerobic
(panel B), where nitrite fell from 0.36 mM to zero in 6.3 h.

**With the former default** ``K_O2_AMX_inh`` = 0.01 g O2/m3, and the
anammox activity fitted to panel B, the model removed 0.060 mM nitrite in
4.5 h under panel A's oxygen (0.046-0.087 mM over 0.3-0.7 % saturation),
against none measured: that inhibition term kept 22 % of the anoxic
activity. No held paper publishes an anammox oxygen inhibition constant, so
the paper-parameter route does not apply; the shipped 0.002 g O2/m3 is this
check's 95 % upper limit, and the validation case in
``test_asm3_2step_anammox_oxygen_inhibition.py`` asserts panel A with it.

This module fits ``K_O2_AMX_inh`` to the two panels with ``aquakin.calibrate``,
the anammox activity alongside it. The biomass is not given and the rate is
``mu_AMX * [XAMX]``, so with the biomass held at a nominal value ``mu_AMX``
carries the activity of both panels (the same sludge); its fitted value is that
activity scale, not a growth-rate estimate. The panels are fitted jointly,
which ``aquakin.profile_likelihood`` (single batch) cannot do, so the profile
of ``K_O2_AMX_inh`` is built from ``calibrate`` at fixed values of it, the
activity refitted at each, on the concentrated likelihood (``loss="nll"``,
``sigma="estimate"``), where the 95 % limit is a rise of 2.13 (``THRESHOLD``: 26
observations and 2 fitted constants, by ``aquakin.profile_likelihood``'s rule for
one noise level).

Result (``CALIBRATED``, ``K_O2_UPPER_95``): the best fit lies on the model's
declared lower bound, 0.001 g O2/m3, because panel A shows no activity at all
and so bounds the constant only from above; the 95 % upper limit is about
0.0023 g O2/m3, and the former 0.01 is rejected (a rise of 12.3). With the
fitted constant the model reproduces panel A within the case's tolerance. The
model's form can therefore match these data, with ``K_O2_AMX_inh`` at or below
0.002 g O2/m3. The oxygen level carries the stated +/- 0.2 % air saturation,
which scales the limit in proportion (about 0.0013 to 0.003).

The batch is a ``BatchReactor``, not an aerated tank: the anammox aerobic decay
lowers the dissolved oxygen of panel A by about 8 % over the run, where the
paper's sparging held it, which shifts the fitted constant by about as much.

References
----------
Strous, M., van Gerven, E., Kuenen, J.G. & Jetten, M.S.M. (1997). Effects of
aerobic and microaerobic conditions on anaerobic ammonium-oxidizing (anammox)
sludge. Applied and Environmental Microbiology 63(6), 2446-2448.
"""

import pytest

import aquakin
from aquakin.integrate.calibration.noise import profile_rise_95
from tests.validation.anammox_oxygen_reference import (
    FIG_2,
    PANEL_A_TOLERANCE,
    build_reactor,
    nitrite_removed,
    panel_data,
)

pytestmark = pytest.mark.validation

#: The fitted values (``fit_oxygen_inhibition``): ``mu_AMX`` the activity
#: scale at ``X_AMX`` (1/d, at the model's 33 degC reference),
#: ``K_O2_AMX_inh`` on the model's lower bound (g O2/m3).
CALIBRATED = {"mu_AMX": 0.0668, "K_O2_AMX_inh": 0.001}
#: g O2/m3: the 95 % profile-likelihood upper limit of ``K_O2_AMX_inh``.
K_O2_UPPER_95 = 0.0023
#: The rise of the profile that bounds it, at 26 - 2 degrees of freedom.
THRESHOLD = profile_rise_95(24.0, 26.0 / 24.0)


def fit_oxygen_inhibition(reactor, free_params, initial_params=None):
    """Fit ``free_params`` to both panels jointly with ``aquakin.calibrate``
    (concentrated likelihood, no priors, the model's declared bounds)."""
    model = reactor.model
    C0s, observations, times = zip(*(panel_data(model, p) for p in FIG_2), strict=True)
    return aquakin.calibrate(
        reactor,
        list(C0s),
        list(observations),
        list(times),
        free_params=free_params,
        initial_params=initial_params,
        observed_species=["SNO2", "SNH4"],
        loss="nll",
        sigma="estimate",
        priors=None,
        laplace=False,
        optimizer=aquakin.OptimizerConfig(n_starts=2),
    )


def profile_point(reactor, k_o2):
    """The concentrated negative log-likelihood with ``K_O2_AMX_inh`` fixed at
    ``k_o2`` and the activity refitted."""
    model = reactor.model
    start = model.default_parameters().at[model.param_index["K_O2_AMX_inh"]].set(k_o2)
    return float(fit_oxygen_inhibition(reactor, ["mu_AMX"], start).loss)


@pytest.fixture(scope="module")
def reactor():
    """The assay batch of the shipped model."""
    return build_reactor(aquakin.load_model("asm3_2step_anammox"))


@pytest.fixture(scope="module")
def fitted(reactor):
    """The joint fit of the activity and the inhibition constant, which ends
    on the constant's lower bound and says so."""
    with pytest.warns(RuntimeWarning, match="ended on an .* bound"):
        return fit_oxygen_inhibition(reactor, ["mu_AMX", "K_O2_AMX_inh"])


def test_calibration_check_reaches_panel_a_with_the_fitted_constant(reactor, fitted):
    """Calibration check: the fit puts ``K_O2_AMX_inh`` on its lower bound
    (the data bound it only from above) at the recorded values, and with them
    the model removes under ``PANEL_A_TOLERANCE`` of nitrite in panel A's
    4.5 h, as measured, while panel B's nitrite is still consumed."""
    assert fitted.at_bound == {"K_O2_AMX_inh": "lower"}
    for name, value in CALIBRATED.items():
        assert fitted.params_named[name] == pytest.approx(value, rel=0.01)
    assert nitrite_removed(reactor, "A_microaerobic", fitted.params, 4.52) < PANEL_A_TOLERANCE
    assert nitrite_removed(reactor, "B_anaerobic", fitted.params, 6.27) > 0.3


def test_calibration_check_profile_rejects_the_shipped_constant(reactor, fitted):
    """Calibration check: on the profile of ``K_O2_AMX_inh``, the recorded
    95 % upper limit is where the likelihood has risen by ``THRESHOLD`` from the best
    fit (bracketed by the grid values either side of it), and the former
    default 0.01 g O2/m3 lies far outside it."""
    best = float(fitted.loss)
    assert profile_point(reactor, 0.0015) - best < THRESHOLD
    assert profile_point(reactor, 0.003) - best > THRESHOLD
    assert 0.0015 < K_O2_UPPER_95 < 0.003
    assert profile_point(reactor, 0.01) - best > 10.0
