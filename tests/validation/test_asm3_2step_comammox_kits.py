"""Validation: the ammonium affinity of the shipped ``asm3_2step_comammox``
against the Michaelis-Menten kinetics Kits et al. (2017) measured for the
comammox isolate *Nitrospira inopinata*.

Kits et al. (2017) measured ammonium-dependent oxygen uptake of early
stationary-phase pure cultures in a 2 mL microrespirometry chamber at the
culture's optimum, 37 degC (online Methods, "Measurements of
substrate-dependent oxygen uptake", PDF p. 5; Extended Data Fig. 3a), and
fitted Michaelis-Menten curves of the total ammonium oxidation rate against
total ammonium: K_m(app) = 0.84 +/- 0.17 uM total ammonium (s.d., n = 6; p.
269, Fig. 1a and Extended Data Fig. 4).

The assay is reproduced as initial rates of a dilute pure culture of the
model's comammox biomass at 37 degC, oxygen at air saturation and alkalinity
not limiting (the medium is buffered), over total ammonium from 0.25 to 20 uM,
the span of the paper's traces; a Michaelis-Menten fit to those rates gives the
model's apparent K_m. The shipped ``K_NH4_CMX`` was taken from this paper, so
the check is partly circular; it tests that the constant is on the paper's
basis (total ammonium, not free ammonia) in the right units, and that no other
switch of the rate shifts the apparent affinity.

The maximum rate is not checked here: the model's temperature correction is
meant for about 10-30 degC, so 37 degC is outside its stated range, and there
the shipped model's maximum rate is about five times the measured one.

References
----------
Kits, K.D., Sedlacek, C.J., Lebedeva, E.V. et al. (2017). Kinetic analysis of a
complete nitrifier reveals an oligotrophic lifestyle. Nature 549(7671),
269-272.
"""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import curve_fit

import aquakin
from aquakin.plant import oxygen_saturation

pytestmark = pytest.mark.validation

#: Kits et al. (2017), p. 269 (Fig. 1a, Extended Data Fig. 4): K_m(app) for
#: total ammonium, uM, mean and s.d. (n = 6).
KM_TOTAL_AMMONIUM = (0.84, 0.17)
ASSAY_T = 310.15  # 37 degC (online Methods, PDF p. 5; Extended Data Fig. 3a)
#: uM total ammonium: the span of the paper's Michaelis-Menten traces, which
#: reach V_max by about 5 uM (p. 269).
AMMONIUM_UM = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0])
G_N_PER_UMOL_L = 0.014  # 1 uM N = 0.014 g N/m3
#: g COD/m3: dilute enough that a 30 s window oxidizes under 0.2 % of the
#: lowest dose, so each rate is an initial rate.
BIOMASS = 1e-3
WINDOW = 0.5 / 1440.0  # 30 s, in d


def initial_rates(model):
    """Initial total-ammonium oxidation rates (g N/m3/d) of the assay of
    ``model`` at each of ``AMMONIUM_UM``."""
    reactor = aquakin.BatchReactor(
        model,
        aquakin.SpatialConditions.uniform(T=ASSAY_T),
        settings=aquakin.SolverSettings(rtol=1e-10),
    )
    zero = dict.fromkeys(model.species, 0.0)
    rates = []
    for ammonium in AMMONIUM_UM:
        start = ammonium * G_N_PER_UMOL_L
        C0 = model.concentrations(
            {
                **zero,
                "SALK": 0.05,
                "SNH4": start,
                "SO2": float(oxygen_saturation(ASSAY_T)),
                "XCMX": BIOMASS,
            }
        )
        sol = reactor.solve(C0, (0.0, WINDOW), t_eval=jnp.array([0.0, WINDOW]))
        used = float(sol.C_named("SNH4")[0] - sol.C_named("SNH4")[1])
        assert used < 2e-3 * start  # an initial rate
        rates.append(used / WINDOW)
    return np.array(rates)


@pytest.fixture(scope="module")
def shipped_rates():
    """The assay's initial rates for the shipped model."""
    return initial_rates(aquakin.load_model("asm3_2step_comammox"))


@pytest.mark.validates("asm3_2step_comammox", source="Kits et al. 2017, the N. inopinata ammonium K_m", against="source_data", parameters="shipped")
def test_apparent_km_matches_kits(shipped_rates):
    """The Michaelis-Menten K_m fitted to the modelled initial rates is within
    two s.d. of the measured 0.84 +/- 0.17 uM total ammonium."""

    def michaelis_menten(s, v_max, k_m):
        return v_max * s / (k_m + s)

    (_, k_m), _ = curve_fit(
        michaelis_menten, AMMONIUM_UM, shipped_rates, p0=(shipped_rates.max(), 1.0)
    )
    mean, sd = KM_TOTAL_AMMONIUM
    assert abs(k_m - mean) <= 2.0 * sd
