"""Calibration check (not a validation): can ``asm3_2step_comammox`` reproduce
the ammonium oxidation kinetics Kits et al. (2017) measured at 37 degC, with
its maximum growth rate in a literature range?

**With the shipped defaults** the model's maximum specific ammonium oxidation
rate at 37 degC (``mu_CMX`` = 0.5 1/d at 20 degC, carried to 37 degC by its
``theta`` = 1.10) is 11.9 g N/(g COD d), against 2.1 measured (14.8 +/- 1.2
umol N per mg protein per h, p. 269), 5.6 times too fast. That is not asserted.
Kits et al. publish no maximum growth rate, so the paper-parameter route does
not apply.

This module fits ``mu_CMX`` and ``K_NH4_CMX`` with ``aquakin.calibrate`` to
the rate data of Fig. 1a (p. 270): the total ammonium oxidation rate of one
culture against total ammonium. Each point is one dataset whose observation is
the model's instantaneous ammonium uptake rate at that ammonium level, read
through ``observation_fn`` from ``model.dCdt``; this is what the microsensor
slopes measured. The biomass is the culture's protein, 7.48 mg/L (Fig. 1a's
own V_max in uM/h over its V_max per protein), converted with 1.416 g COD/g VSS
(C5H7O2N) over 0.6 +/- 0.1 g protein per g biomass (Strous et al. 1998, p. 593,
an autotrophic nitrogen-cycle enrichment), which is uncertain by +/- 17 %.

Result:

- With ``mu_CMX`` bounded to the literature range 0.15-0.69 1/d (Mehrani et al.
  2021: 0.69 the literature start value of their Table 1, 0.15 their estimate,
  abstract), the fit ends with ``mu_CMX`` on the lower bound and ``K_NH4_CMX``
  on its upper one, and misses the data by a residual s.d. of 45 uM/h.
- With the model's declared bounds, it reaches the data as closely as Kits'
  own Michaelis-Menten curve does (residual s.d. 6.1 uM/h for both) at
  ``mu_CMX`` = 0.078 +/- 0.002 1/d (plus the 17 % of the protein conversion)
  and ``K_NH4_CMX`` = 0.0085 +/- 0.0019 g N/m3 (0.61 uM; Kits fitted
  0.65 +/- 0.12 uM to the same points).

So the model matches these data only with ``mu_CMX`` below the literature
range: the miss is not one of the 20 degC value but of carrying it to 37 degC.
A ``theta`` correction has no optimum, so it multiplies the 20 degC rate by
five at 37 degC, the organism's optimum (Extended Data Fig. 3a), where a
mainstream-range ``mu_CMX`` then cannot match a rate measured at that optimum.
The model's temperature correction is meant for about 10-30 degC, so this
37 degC rate lies outside its stated range; we found no published comammox
data at mainstream temperatures to support a form with an optimum.

References
----------
Kits, K.D., Sedlacek, C.J., Lebedeva, E.V. et al. (2017). Kinetic analysis of a
complete nitrifier reveals an oligotrophic lifestyle. Nature 549(7671),
269-272.

Mehrani, M.-J., Lu, X., Kowal, P., Sobotka, D. & Makinia, J. (2021). Journal
of Environmental Management 297, 113223 (comammox in nitrification models;
doi:10.1016/j.jenvman.2021.113223).

Strous, M., Heijnen, J.J., Kuenen, J.G. & Jetten, M.S.M. (1998). The
sequencing batch reactor as a powerful tool for the study of slowly growing
anaerobic ammonium-oxidizing microorganisms. Applied Microbiology and
Biotechnology 50(5), 589-596.
"""

import jax.numpy as jnp
import pytest

import aquakin
from aquakin.plant import oxygen_saturation

pytestmark = pytest.mark.validation

T_ASSAY = 310.15  # 37 degC (online Methods, PDF p. 5; Extended Data Fig. 3a)
#: Kits et al. (2017), Fig. 1a (p. 270): total ammonium (uM) and its oxidation
#: rate (uM N/h), digitized (300 dpi; markers located by their centroids, the
#: axes by their lines and by matching the inset to the main plot; +/- 0.2 uM
#: below 5 uM, +/- 1 uM above, +/- 0.5 uM/h). The points below 50 uM are read
#: from the inset.
FIG_1A = [
    (0.24, 37.6), (0.94, 50.1), (2.33, 76.5), (4.80, 82.9), (16.6, 86.4),
    (40.3, 96.5), (64.6, 91.8), (112.6, 95.2), (232.4, 105.7),
]
#: mg protein/L of this culture: Fig. 1a's V_max of 95.7 uM N/h over its
#: 12.8 umol N per mg protein per h.
PROTEIN = 95.7 / 12.8
#: g COD per g protein: 1.416 g COD/g VSS over 0.6 g protein/g biomass.
COD_PER_PROTEIN = 1.416 / 0.6
G_N_PER_UMOL_L = 0.014  # 1 uM N = 0.014 g N/m3
HOURS_PER_DAY = 24.0
#: 1/d: the literature range of ``mu_CMX`` (Mehrani et al. 2021).
MU_CMX_LITERATURE = (0.15, 0.69)

#: The fit with the model's declared bounds (``fit_kinetics``).
CALIBRATED = {"mu_CMX": 0.0775, "K_NH4_CMX": 0.00853}
#: uM N/h: the residual s.d. of each fit.
RESIDUAL_SD = {"declared_bounds": 6.1, "literature_range": 44.9}
#: Kits et al. (2017), Fig. 1a (p. 270): their fit to these points,
#: K_m(app) (uM) and V_max (uM N/h).
KITS_FIT = (0.65, 95.7)


def kits_curve_residual_sd():
    """The residual s.d. (uM N/h) of Kits' own Michaelis-Menten curve on
    ``FIG_1A``: how closely that form reaches the digitized points."""
    k_m, v_max = KITS_FIT
    residuals = [v - v_max * s / (k_m + s) for s, v in FIG_1A]
    return float(jnp.sqrt(jnp.mean(jnp.asarray(residuals) ** 2)))


def build_reactor(model):
    """A batch of ``model`` at the assay temperature."""
    return aquakin.BatchReactor(
        model,
        aquakin.SpatialConditions.uniform(T=T_ASSAY),
        settings=aquakin.SolverSettings(rtol=1e-8),
    )


def assay_state(model, ammonium_um):
    """The culture at the injection: ``ammonium_um`` uM total ammonium, air
    saturation, the buffered medium and the culture's biomass."""
    zero = dict.fromkeys(model.species, 0.0)
    return model.concentrations(
        {
            **zero,
            "SALK": 0.05,  # the medium is buffered
            "SNH4": ammonium_um * G_N_PER_UMOL_L,
            "SO2": float(oxygen_saturation(T_ASSAY)),
            "XCMX": PROTEIN * COD_PER_PROTEIN,
        }
    )


def uptake_rate_um_per_h(reactor, params, ammonium_um):
    """The culture's instantaneous ammonium oxidation rate (uM N/h) at
    ``ammonium_um`` with ``params``, as the microsensor slopes measured it."""
    model = reactor.model
    conditions = reactor.conditions.fields
    rate = -model.dCdt(assay_state(model, ammonium_um), params, conditions, 0)[model.species_index["SNH4"]]
    return float(rate) / (G_N_PER_UMOL_L * HOURS_PER_DAY)


def fit_kinetics(reactor, bounds=None):
    """Fit ``mu_CMX`` and ``K_NH4_CMX`` to ``FIG_1A`` with
    ``aquakin.calibrate`` (concentrated likelihood, no priors), each point a
    dataset observed through the instantaneous ammonium uptake rate; ``bounds``
    overrides the model's declared ones."""
    model = reactor.model
    conditions = reactor.conditions.fields
    ammonium = model.species_index["SNH4"]

    def uptake_rate(C, params):
        return -model.dCdt(C, params, conditions, 0)[ammonium]

    C0s = [assay_state(model, s) for s, _ in FIG_1A]
    rates = [jnp.array([[v * G_N_PER_UMOL_L * HOURS_PER_DAY]]) for _, v in FIG_1A]
    times = [jnp.array([1e-7]) for _ in FIG_1A]  # the state at the injection
    return aquakin.calibrate(
        reactor,
        C0s,
        rates,
        times,
        free_params=["mu_CMX", "K_NH4_CMX"],
        observation_fn=uptake_rate,
        loss="nll",
        sigma="estimate",
        priors=None,
        optimizer=aquakin.OptimizerConfig(n_starts=3, bounds=bounds),
    )


def residual_sd_um_per_h(result):
    """The fit's residual s.d., in the figure's uM N/h."""
    return float(result.sigma_estimate[0]) / (G_N_PER_UMOL_L * HOURS_PER_DAY)


@pytest.fixture(scope="module")
def reactor():
    """The assay batch of the shipped model."""
    return build_reactor(aquakin.load_model("asm3_2step_comammox"))


def test_calibration_check_matches_the_data_only_below_the_literature_range(reactor):
    """Calibration check: with the model's declared bounds the fit reaches the
    data as closely as Kits' own curve (its residual s.d. no larger, to the
    0.5 uM/h reading error) at the recorded values, its K_NH4 within two s.e.
    of Kits' fit to the same points (0.65 +/- 0.12 uM), and its ``mu_CMX``
    below the literature range even with the protein conversion's 17 %
    added."""
    fit = fit_kinetics(reactor)
    assert not fit.at_bound
    for name, value in CALIBRATED.items():
        assert fit.params_named[name] == pytest.approx(value, rel=0.02)
    assert residual_sd_um_per_h(fit) <= kits_curve_residual_sd() + 0.5
    k_um = fit.params_named["K_NH4_CMX"] / G_N_PER_UMOL_L
    assert abs(k_um - 0.65) <= 2.0 * 0.12
    assert fit.params_named["mu_CMX"] * 1.17 < MU_CMX_LITERATURE[0]


def test_calibration_check_misses_the_data_within_the_literature_range(reactor):
    """Calibration check: with ``mu_CMX`` held to its literature range the fit
    ends on the range's lower end and misses the data, its residual s.d.
    above five times the unbounded fit's."""
    with pytest.warns(RuntimeWarning, match="ended on an .* bound"):
        fit = fit_kinetics(reactor, bounds={"mu_CMX": MU_CMX_LITERATURE})
    assert fit.at_bound["mu_CMX"] == "lower"
    assert residual_sd_um_per_h(fit) > 5.0 * RESIDUAL_SD["declared_bounds"]
