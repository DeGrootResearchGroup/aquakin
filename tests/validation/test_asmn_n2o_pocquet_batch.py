"""Calibration check: the shipped two-pathway AOB models (``asmn_n2o``,
``asm3_2step_n2o`` and ``asm3_2step_n2o_nhx``) reproduce the N2O emission
factors of the Pocquet et al. (2016) nitritation batch tests.

These batch tests are the data the paper calibrated its model on (p. 950,
section 3.1, and p. 952, section 3.2: Table 1 and Fig. 2 are the calibration
series, NO measurements included). Agreement here shows that the shipped
models carry the published parameter set faithfully; it is not an independent
validation of the model.

Pocquet et al. (2016, Table 1) spiked a nitritating sludge (no NOB activity)
with 10.5 mg N/L of ammonium at six initial nitrite levels, held dissolved
oxygen at 2 mg/L and the temperature at 27.9 degC, and measured the N2O emitted
per unit of ammonium oxidized. The emission factor rose in proportion to the
free nitrous acid (HNO2) concentration, from 0.12 % to 4.6 %, because the
nitrifier-denitrification (ND) pathway reduces HNO2 to N2O.

Each test is run here as a 1.43 L aerated tank with no flow, its DO held at
2 mg/L by the tank's controller, its NO stripped by the aeration (AOB consume
NO, so its loss changes the kinetics), and its N2O left in the liquid (no
modelled process consumes N2O without heterotrophs, so the N2O left at the end
is all the N2O formed). The pH of each test is the one that gives the paper's
ratio of HNO2 to nitrite at the start, through each model's own HNO2 pKa
(``asmn_n2o``'s Anthonisen equilibrium, the ASM3 models' fixed 3.4). Ammonia
oxidation on total ammonium (``asm3_2step_n2o_nhx``) gives the same emission
factors as on free ammonia here: at pH 8.3 and 28 degC the spike saturates both
forms. The paper does not give the AOB
concentration; it sets only how fast the spike is oxidized, which does not
change the emission factor (within 4 % between 150 and 600 g COD/m3), so it is
chosen to oxidize the spike in about 10 minutes, as in the paper's Fig. 2.

Two checks against the data:

- the emission factor rises with HNO2, and its slope against the end-of-test
  HNO2 (the axis of the paper's Fig. 3a) matches the measured slope;
- at the highest nitrite level, where the ND pathway dominates, the emission
  factor matches the measured one.

At the two lowest nitrite levels the model overpredicts the measured emission
factor (0.8-1.0 % against 0.12-0.16 %), as the paper's own model does there
(Fig. 3a), so those two points are checked only through the slope.

References
----------
Pocquet, M., Wu, Z., Queinnec, I. & Sperandio, M. (2016). A two pathway model
for N2O emissions by ammonium oxidizing bacteria supported by the NO/N2O
variation. Water Research 88, 948-959.
"""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import Aeration, CSTRUnit, Plant
from aquakin.plant.influent import InfluentSeries

pytestmark = pytest.mark.validation

#: Pocquet et al. (2016), Table 1: nitrite at the start (mg N/L), HNO2 at the
#: start and end (ug N/L; the table's header says mg N/L, but its Fig. 3 and
#: the text give ug N/L, which the nitrite levels at pH 8.3 confirm), and the
#: measured N2O emission factor (g N2O-N per g NH4-N oxidized).
TABLE_1 = [
    # NO2 start, HNO2 start, HNO2 end, N2O EF
    (10.5, 0.07, 0.15, 0.0016),
    (22.5, 0.11, 0.16, 0.0012),
    (20.5, 0.15, 0.22, 0.0083),
    (36.5, 0.22, 0.28, 0.0089),
    (68.5, 0.50, 0.57, 0.0261),
    (112.5, 0.87, 0.95, 0.0458),
]
NH4_SPIKE = 10.5  # mg N/L
T_K = 273.15 + 27.9
DO = 2.0  # mg O2/L
VOLUME = 1.43e-3  # m3
X_AOB = 300.0  # g COD/m3, oxidizes the spike in about 10 minutes
T_END = 20.0 / 1440.0  # 20 minutes, in days
#: kLa(NO)/kLa(O2): the square root of the diffusivity ratio, close to 1 for
#: NO (the emission factors do not change between 0.8 and 1.2).
NO_STRIPPING = 1.0


#: Per model: its oxygen, ammonium and AOB names, its alkalinity in the feed
#: and at the start (in its own units: mol/m3 for ASMN, kmol/m3 for ASM3), and
#: its HNO2 pKa at the test temperature.
MODELS = {
    "asmn_n2o": {
        "SO": "SO", "SNH": "SNH", "XAOB": "XB_AOB", "SALK": (5.0, 10.0),
        "pKa": lambda model: 2300.0 / (T_K * math.log(10.0)),
    },
    **{
        name: {
            "SO": "SO2", "SNH": "SNH4", "XAOB": "XAOB", "SALK": (0.005, 0.01),
            "pKa": lambda model: float(
                model.default_parameters()[model.param_index["pKa_HNO2"]]),
        }
        for name in ("asm3_2step_n2o", "asm3_2step_n2o_nhx")
    },
}


def _ph_for(pka, no2, hno2_ug):
    """The pH at which the model's HNO2 share of nitrite (``pH_switch`` on its
    ``pka``) equals the table's."""
    return pka + math.log10(no2 / (hno2_ug * 1e-3) - 1.0)


def _emission_factor(model, names, no2, hno2_start):
    """N2O formed per ammonium oxidized in one batch test."""
    so, snh = names["SO"], names["SNH"]
    alk_feed, alk_start = names["SALK"]
    zero = dict.fromkeys(model.species, 0.0)
    plant = Plant("pocquet_batch", time_unit="d")
    plant.add_unit(
        CSTRUnit(
            name="tank",
            model=model,
            volume=VOLUME,
            input_port_names=["inlet"],
            conditions={"T": T_K, "pH": _ph_for(names["pKa"](model), no2, hno2_start)},
            # A laboratory reactor's kLa is far above a full-scale tank's, so
            # the controller's range and gains are widened to hold DO at 2
            # through the oxygen demand of the spike.
            aeration=Aeration(
                species=so,
                do_setpoint=DO,
                stripped={"SNO": NO_STRIPPING},
                kla_max=1e5,
                kla_offset=3000.0,
                Kp=2000.0,
                Ti=1e-4,
                Tt=5e-5,
            ),
        )
    )
    no_feed = model.concentrations({**zero, "SALK": alk_feed})
    plant.add_influent(
        "feed",
        InfluentSeries(
            t=jnp.asarray([0.0, 1.0]),
            Q=jnp.zeros(2),
            C=jnp.tile(no_feed, (2, 1)),
            model=model,
        ),
        to="tank.inlet",
    )
    C0 = model.concentrations(
        {**zero, "SALK": alk_start, so: DO, snh: NH4_SPIKE, "SNO2": no2, names["XAOB"]: X_AOB}
    )
    sol = plant.solve(
        t_span=(0.0, T_END),
        t_eval=jnp.linspace(0.0, T_END, 21),
        y0=plant.initial_state({"tank": C0}),
        rtol=1e-7,
        atol=1e-9,
    )
    do = np.asarray(sol.C_named("tank", so))
    # DO held at the paper's 2 mg/L throughout (the controller's transient).
    assert np.abs(do - DO).max() < 0.05
    snh_end = float(sol.C_named("tank", snh)[-1])
    assert snh_end < 0.01 * NH4_SPIKE  # the spike is oxidized
    return float(sol.C_named("tank", "SN2O")[-1]) / (NH4_SPIKE - snh_end)


@pytest.fixture(scope="module", params=sorted(MODELS))
def emission_factors(request):
    model = request.getfixturevalue(request.param)
    names = MODELS[request.param]
    return np.array([_emission_factor(model, names, no2, h0) for no2, h0, _, _ in TABLE_1])


def test_n2o_emission_factor_rises_with_hno2_at_the_measured_slope(emission_factors):
    """The modelled emission factor increases with HNO2, and its least-squares
    slope against the end-of-test HNO2 is within 15 % of the measured slope
    (the paper estimates the N2O measurements to 10 %)."""
    hno2_end = np.array([row[2] for row in TABLE_1])
    measured = np.array([row[3] for row in TABLE_1])
    assert np.all(np.diff(emission_factors) > 0.0)
    slope_model = np.polyfit(hno2_end, emission_factors, 1)[0]
    slope_measured = np.polyfit(hno2_end, measured, 1)[0]
    assert slope_model == pytest.approx(slope_measured, rel=0.15)


def test_n2o_emission_factor_at_high_nitrite_matches_the_measurement(emission_factors):
    """At 112.5 mg N/L nitrite (HNO2 0.87-0.95 ug N/L), where the ND pathway
    makes nearly all the N2O, the emission factor is within 20 % of the
    measured 4.58 % (measurement uncertainty 10 %, and the paper's own model
    gives about 5 % here, Fig. 3a)."""
    assert emission_factors[-1] == pytest.approx(TABLE_1[-1][3], rel=0.2)
