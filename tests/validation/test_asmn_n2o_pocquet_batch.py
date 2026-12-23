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

from aquakin import composition_table
from aquakin.plant import Aeration, CSTRUnit, Plant, PlantObservable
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


def _add_batch_tank(plant, name, model, names, no2, hno2_start):
    """Add one Table 1 batch test to ``plant``: a 1.43 L tank at the test's
    pH, its DO held at 2 mg/L and its NO stripped by the aeration, with a
    zero-flow feed; returns its state at the ammonium spike."""
    so, snh = names["SO"], names["SNH"]
    alk_feed, alk_start = names["SALK"]
    zero = dict.fromkeys(model.species, 0.0)
    plant.add_unit(
        CSTRUnit(
            name=name,
            model=model,
            volume=VOLUME,
            input_port_names=["inlet"],
            conditions={"T": T_K, "pH": _ph_for(names["pKa"](model), no2, hno2_start)},
            # A laboratory reactor's kLa is far above a full-scale tank's, so
            # the controller's range and gains are widened to hold DO at 2
            # through the oxygen demand of the spike (within 0.013 mg/L for
            # every model at these gains).
            aeration=Aeration(
                species=so,
                do_setpoint=DO,
                stripped={"SNO": NO_STRIPPING},
                kla_max=1e5,
                kla_offset=3000.0,
                Kp=5000.0,
                Ti=1e-4,
                Tt=5e-5,
            ),
        )
    )
    no_feed = model.concentrations({**zero, "SALK": alk_feed})
    plant.add_influent(
        f"{name}_feed",
        InfluentSeries(
            t=jnp.asarray([0.0, 1.0]),
            Q=jnp.zeros(2),
            C=jnp.tile(no_feed, (2, 1)),
            model=model,
        ),
        to=f"{name}.inlet",
    )
    return model.concentrations(
        {**zero, "SALK": alk_start, so: DO, snh: NH4_SPIKE, "SNO2": no2, names["XAOB"]: X_AOB}
    )


def emission_factor(model, names, no2, hno2_start):
    """N2O formed per ammonium oxidized in one batch test."""
    so, snh = names["SO"], names["SNH"]
    plant = Plant("pocquet_batch", time_unit="d")
    C0 = _add_batch_tank(plant, "tank", model, names, no2, hno2_start)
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


def table1_emission_factors(model, names):
    """The model's N2O emission factor in each Table 1 batch."""
    return np.array([emission_factor(model, names, no2, h0) for no2, h0, _, _ in TABLE_1])


@pytest.fixture(scope="module", params=sorted(MODELS))
def emission_factors(request):
    model = request.getfixturevalue(request.param)
    return table1_emission_factors(model, MODELS[request.param])


@pytest.mark.validates(
    "asm3_2step_n2o", "asm3_2step_n2o_nhx", "asmn_n2o",
    source="Pocquet et al. 2016, Table 1",
    against="source_data",
    parameters="shipped",
)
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


@pytest.mark.validates(
    "asm3_2step_n2o", "asm3_2step_n2o_nhx", "asmn_n2o",
    source="Pocquet et al. 2016, Table 1",
    against="source_data",
    parameters="shipped",
)
def test_n2o_emission_factor_at_high_nitrite_matches_the_measurement(emission_factors):
    """At 112.5 mg N/L nitrite (HNO2 0.87-0.95 ug N/L), where the ND pathway
    makes nearly all the N2O, the emission factor is within 20 % of the
    measured 4.58 % (measurement uncertainty 10 %, and the paper's own model
    gives about 5 % here, Fig. 3a)."""
    assert emission_factors[-1] == pytest.approx(TABLE_1[-1][3], rel=0.2)


# --- Calibration check: can the model match Table 1's NO and N2O together? ---
#
# With Pocquet's own parameter set (Table 5, p. 952, which the shipped models
# carry value for value) the models give NO emission factors near 0.024 %, a
# third of the measured 0.069 % (asmn_n2o, whose ammonia oxidation follows
# ASMN process R9, gives 0.015 %). Pocquet's model matched them (Fig. 3b), so a
# constant may be the cause. The fit below asks whether the model can match
# the NO and the N2O of Table 1 together. It fits the data it is judged on, so
# it is a calibration, not a validation; it changes no shipped default.
#
# Fisher information over K_NO_AOB_HAO, the NN and ND reduction factors,
# K_NO_AOB_NN, K_HNO2_AOB and K_O2_AOB_ND at the shipped values ranks
# K_NO_AOB_HAO identifiable (relative std 21 %); each reduction factor is
# perfectly confounded with its affinity (eta_ND with K_O2_AOB_ND at fixed DO,
# eta_NN with K_NO_AOB_NN). The fit takes K_NO_AOB_HAO and the ND factor,
# within the models' declared bounds, everything else at the shipped value.
#
# Result, the same for the three models: the fit reaches the NO data (mean NO
# emission factor 0.067-0.069 % against 0.069 %), with K_NO_AOB_HAO 2.6-2.9
# times Pocquet's 3e-4 +- 2e-5 g N/m3 (4.7 times for asmn_n2o) and the ND
# factor 0.145-0.146 against 0.250 +- 0.011. The N2O then misses: its slope
# against HNO2 is 0.61 of the measured and the highest-nitrite factor 0.71 of
# the measured, outside the 15 % and 20 % of the checks above. More NO feeds
# more NN N2O, which the fit offsets by cutting the ND pathway. Freeing the NN factor and K_HNO2_AOB too
# drives the NN factor to its lower bound (1e-5) and the ND factor to its upper
# bound (1.0). So the model cannot match the NO and the N2O of Table 1
# together with in-range constants; Pocquet's match likely rests on an NO gas
# transfer the paper does not publish.

#: Pocquet et al. (2016), Table 1 (p. 950): measured NO emission factor of
#: each run (g NO-N per g NH4-N oxidized), in TABLE_1's order. The paper finds
#: no significant change between the runs (p. 952), so they are replicates of
#: one factor: mean 0.069 %, standard deviation 0.017 % (24 %, more than the
#: 20 % confidence interval stated on p. 950).
NO_EF = [0.000811, 0.000484, 0.000805, 0.000475, 0.000814, 0.000770]
#: N in the tank apart from the stripped NO: TN leaves out the gases, so the
#: dissolved NO and N2O are added back. With N2O not stripped, the fall of this
#: measure over a test is the NO emitted.
N_LEFT = "N_left = TN + [SNO] + [SN2O]"
#: Each model's name for the ND reduction factor.
ETA_ND = {"asmn_n2o": "eta_ND", "asm3_2step_n2o": "eta_AOB_ND", "asm3_2step_n2o_nhx": "eta_AOB_ND"}
#: The calibrated constants (value, Laplace standard deviation) from
#: ``fit_no_calibration``; neither is on a bound.
NO_CALIBRATION = {
    "asm3_2step_n2o": {"K_NO_AOB_HAO": (8.26e-4, 0.84e-4), "eta_AOB_ND": (0.1451, 0.0082)},
    "asm3_2step_n2o_nhx": {"K_NO_AOB_HAO": (7.73e-4, 0.78e-4), "eta_AOB_ND": (0.1450, 0.0082)},
    "asmn_n2o": {"K_NO_AOB_HAO": (1.40e-3, 0.14e-3), "eta_ND": (0.1456, 0.0082)},
}


def table1_plant(model, names):
    """All six Table 1 tests as one plant of six separate tanks (``run1`` ..
    ``run6``, each at its own pH), so one solve fits them jointly. Returns the
    plant, its initial state and each tank's start state."""
    plant = Plant("pocquet_table1", time_unit="d")
    starts = [
        _add_batch_tank(plant, f"run{k}", model, names, no2, hno2)
        for k, (no2, hno2, _, _) in enumerate(TABLE_1, 1)
    ]
    y0 = plant.initial_state({f"run{k}": c for k, c in enumerate(starts, 1)})
    return plant, y0, starts


def table1_observations(model, starts):
    """Observations at the end of the tests, shape (1, 12): per run, the N2O
    left in the liquid and the N left after the NO emitted (from the start N,
    by the model's composition), with their standard deviations: 10 % on N2O
    (p. 950) and the runs' scatter on NO. The N2O of the two lowest-nitrite
    runs is left out (NaN), as the paper's own model misses it (Fig. 3a)."""
    comp = composition_table(model)
    n_of = np.array([comp[s].get("N", 0.0) for s in model.species])
    no_sd = float(np.std(NO_EF, ddof=1)) * NH4_SPIKE
    obs, sigma = [], []
    for k, (start, (_, _, _, ef)) in enumerate(zip(starts, TABLE_1, strict=True)):
        obs += [ef * NH4_SPIKE if k >= 2 else np.nan, float(n_of @ np.asarray(start)) - NO_EF[k] * NH4_SPIKE]
        sigma += [0.1 * ef * NH4_SPIKE, no_sd]
    return np.array([obs]), np.array([sigma])


def table1_observables():
    return [PlantObservable(f"run{k}", ["SN2O", N_LEFT]) for k in range(1, 7)]


def fit_no_calibration(model, names):
    """Fit K_NO_AOB_HAO and the ND factor to Table 1's NO and N2O (about 5-8
    minutes); returns the :class:`aquakin.CalibrationResult`."""
    plant, y0, starts = table1_plant(model, names)
    obs, sigma = table1_observations(model, starts)
    free = [f"{model.name}.K_NO_AOB_HAO", f"{model.name}.{ETA_ND[model.name]}"]
    return plant.calibrate(
        obs, jnp.asarray([T_END]), free, observables=table1_observables(),
        t_span=(0.0, T_END), y0=y0, loss="nll", sigma=sigma, priors=None, laplace=True,
    )


def table1_emissions(model, names, values):
    """NO and N2O emission factors of the six tests at the model's defaults
    with ``values`` (bare parameter names) changed."""
    plant, y0, starts = table1_plant(model, names)
    params = plant.parameter_values({f"{model.name}.{k}": v for k, v in values.items()})
    sol = plant.solve(t_span=(0.0, T_END), t_eval=jnp.asarray([T_END]), y0=y0, params=params,
                      rtol=1e-7, atol=1e-9)
    comp = composition_table(model)
    n_of = np.array([comp[s].get("N", 0.0) for s in model.species])
    no, n2o = [], []
    for k, start in enumerate(starts, 1):
        end = np.array([float(sol.C_named(f"run{k}", s)[-1]) for s in model.species])
        oxidized = NH4_SPIKE - end[model.species.index(names["SNH"])]
        no.append((n_of @ np.asarray(start) - n_of @ end) / oxidized)
        n2o.append(end[model.species.index("SN2O")] / oxidized)
    return np.array(no), np.array(n2o)


@pytest.fixture(scope="module", params=sorted(MODELS))
def calibrated_emissions(request):
    model = request.getfixturevalue(request.param)
    values = {k: v for k, (v, _) in NO_CALIBRATION[request.param].items()}
    return table1_emissions(model, MODELS[request.param], values)


def test_calibration_check_calibrated_no_matches_table_1(calibrated_emissions):
    """Calibration check (fits the data it is judged on): with the calibrated
    K_NO_AOB_HAO and ND factor, the mean NO emission factor of the six tests
    is within two standard errors of the measured mean (the runs are
    replicates, p. 952: 0.069 +- 2 x 0.0068 %). With the shipped defaults it
    is about 0.024 % (0.015 % for asmn_n2o). The N2O at these values misses
    (module comment above) and is not asserted."""
    no, _ = calibrated_emissions
    standard_error = np.std(NO_EF, ddof=1) / math.sqrt(len(NO_EF))
    assert abs(no.mean() - np.mean(NO_EF)) < 2.0 * standard_error


@pytest.mark.slow
def test_calibration_check_fit_reproduces_recorded_values(asm3_2step_n2o):
    """Rerun the NO calibration for asm3_2step_n2o (about 5 minutes) and check
    it returns the recorded constants within their standard deviations, off
    their bounds, so NO_CALIBRATION stays what the fit gives."""
    res = fit_no_calibration(asm3_2step_n2o, MODELS["asm3_2step_n2o"])
    assert not res.at_bound
    for name, (value, std) in NO_CALIBRATION["asm3_2step_n2o"].items():
        assert float(res.params_named[f"asm3_2step_n2o.{name}"]) == pytest.approx(value, abs=std)
