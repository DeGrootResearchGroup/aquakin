"""Calibration check (not a validation): can ``asm3_2step_anammox`` reproduce
the oxygen inhibition Strous et al. (1997) measured, and with what inhibition
constant?

Strous et al. (1997, Fig. 2, p. 2447) ran anammox sludge at 32 degC in two
consecutive experiments: under 0.5 +/- 0.2 % of air saturation (panel A),
where neither ammonium nor nitrite was consumed over 4.5 h, and fully anaerobic
(panel B), where nitrite fell from 0.36 mM to zero in 6.3 h.

**With the shipped defaults** (``K_O2_AMX_inh`` = 0.01 g O2/m3), and the
anammox activity fitted to panel B, the model removes 0.060 mM nitrite in
4.5 h under panel A's oxygen (0.046-0.087 mM over 0.3-0.7 % saturation),
against none measured: the shipped inhibition term keeps 22 % of the anoxic
activity. That is not asserted. No held paper publishes an anammox oxygen
inhibition constant, so the paper-parameter route does not apply.

This module fits ``K_O2_AMX_inh`` to the two panels with ``aquakin.calibrate``,
the anammox activity alongside it. The biomass is not given and the rate is
``mu_AMX * [XAMX]``, so with the biomass held at a nominal value ``mu_AMX``
carries the activity of both panels (the same sludge); its fitted value is that
activity scale, not a growth-rate estimate. The panels are fitted jointly,
which ``aquakin.profile_likelihood`` (single batch) cannot do, so the profile
of ``K_O2_AMX_inh`` is built from ``calibrate`` at fixed values of it, the
activity refitted at each, on the concentrated likelihood (``loss="nll"``,
``sigma="estimate"``), where a rise of 1.92 is the 95 % limit.

Result (``CALIBRATED``, ``K_O2_UPPER_95``): the best fit lies on the model's
declared lower bound, 0.001 g O2/m3, because panel A shows no activity at all
and so bounds the constant only from above; the 95 % upper limit is about
0.0022 g O2/m3, and the shipped 0.01 is rejected (a rise of 12.3). With the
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

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import oxygen_saturation

pytestmark = pytest.mark.validation

N_MOLAR_MASS = 14.0  # g N/mol: the figure is in mM, the model in g N/m3
T_ASSAY = 305.15  # 32 degC (p. 2446)
#: g O2/m3: 0.5 % of air saturation at 32 degC (Fig. 2A).
DO_PANEL_A = 0.005 * float(oxygen_saturation(T_ASSAY))

#: Strous et al. (1997), Fig. 2 (p. 2447), digitized (rendered at 400 dpi,
#: markers located by their centroids, axes by their lines; +/- 0.005 mM, and
#: markers less than 0.5 h apart merge, so those times are +/- 0.2 h): time in
#: h, then nitrite and ammonium in mM.
FIG_2 = {
    "B_anaerobic": [
        (0.0, 0.355, 0.598), (0.97, 0.290, 0.568), (1.80, 0.225, 0.545),
        (3.16, 0.165, 0.446), (3.95, 0.121, 0.413), (4.99, 0.063, 0.410),
        (6.27, 0.010, 0.383),
    ],
    "A_microaerobic": [
        (0.0, 0.313, 0.456), (0.42, 0.313, 0.467), (1.04, 0.315, 0.438),
        (2.04, 0.314, 0.432), (2.50, 0.314, 0.434), (4.52, 0.312, 0.446),
    ],
}
#: g COD/m3: the nominal biomass; ``mu_AMX`` carries the fitted activity.
X_AMX = 40.0

#: The fitted values (``fit_oxygen_inhibition``): ``mu_AMX`` the activity
#: scale at ``X_AMX`` (1/d, at the model's 33 degC reference),
#: ``K_O2_AMX_inh`` on the model's lower bound (g O2/m3).
CALIBRATED = {"mu_AMX": 0.0668, "K_O2_AMX_inh": 0.001}
#: g O2/m3: the 95 % profile-likelihood upper limit of ``K_O2_AMX_inh``.
K_O2_UPPER_95 = 0.0022
#: mM: the case's tolerance on panel A's nitrite removal over 4.5 h. The
#: removal is the difference of two readings of +/- 0.005 mM each, so up to
#: 0.01 mM; twice that.
PANEL_A_TOLERANCE = 0.02


def build_reactor(model):
    """A batch of ``model`` at the assay temperature."""
    return aquakin.BatchReactor(
        model,
        aquakin.SpatialConditions.uniform(T=T_ASSAY),
        settings=aquakin.SolverSettings(rtol=1e-8),
    )


def panel_data(model, panel):
    """One panel's initial state, observations (nitrite, ammonium; g N/m3)
    and observation times (d)."""
    data = np.array(FIG_2[panel])
    zero = dict.fromkeys(model.species, 0.0)
    do = DO_PANEL_A if panel == "A_microaerobic" else 0.0
    C0 = model.concentrations(
        {
            **zero,
            "SALK": 0.005,
            "SNO2": data[0, 1] * N_MOLAR_MASS,
            "SNH4": data[0, 2] * N_MOLAR_MASS,
            "SO2": do,
            "XAMX": X_AMX,
        }
    )
    return C0, jnp.asarray(data[:, 1:] * N_MOLAR_MASS), jnp.asarray(data[:, 0] / 24.0)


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


def nitrite_removed(reactor, panel, params, hours):
    """Nitrite removed (mM) over ``hours`` from the panel's start."""
    C0, _, _ = panel_data(reactor.model, panel)
    t_end = hours / 24.0
    sol = reactor.solve(C0, (0.0, t_end), t_eval=jnp.array([0.0, t_end]), params=params)
    no2 = np.asarray(sol.C_named("SNO2"))
    return float(no2[0] - no2[-1]) / N_MOLAR_MASS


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
    95 % upper limit is where the likelihood has risen by 1.92 from the best
    fit (bracketed by the grid values either side of it), and the shipped
    0.01 g O2/m3 lies far outside it."""
    best = float(fitted.loss)
    assert profile_point(reactor, 0.0015) - best < 1.92
    assert profile_point(reactor, 0.003) - best > 1.92
    assert 0.0015 < K_O2_UPPER_95 < 0.003
    assert profile_point(reactor, 0.01) - best > 10.0
