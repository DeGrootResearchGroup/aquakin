"""Strous et al. (1997, Fig. 2): the oxygen-inhibition batches of anammox
sludge, and the batch that reproduces them, shared by the calibration check
(``test_asm3_2step_anammox_oxygen_calibration.py``) and the validation case
(``test_asm3_2step_anammox_oxygen_inhibition.py``).

Panel A ran under 0.5 +/- 0.2 % of air saturation, panel B fully anaerobic,
both at 32 degC with the same sludge (p. 2446).

References
----------
Strous, M., van Gerven, E., Kuenen, J.G. & Jetten, M.S.M. (1997). Effects of
aerobic and microaerobic conditions on anaerobic ammonium-oxidizing (anammox)
sludge. Applied and Environmental Microbiology 63(6), 2446-2448.
"""

import jax.numpy as jnp
import numpy as np

import aquakin
from aquakin.plant import oxygen_saturation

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


def nitrite_removed(reactor, panel, params, hours):
    """Nitrite removed (mM) over ``hours`` from the panel's start."""
    C0, _, _ = panel_data(reactor.model, panel)
    t_end = hours / 24.0
    sol = reactor.solve(C0, (0.0, t_end), t_eval=jnp.array([0.0, t_end]), params=params)
    no2 = np.asarray(sol.C_named("SNO2"))
    return float(no2[0] - no2[-1]) / N_MOLAR_MASS
