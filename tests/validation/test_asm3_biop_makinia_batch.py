"""The shipped ``asm3_biop`` against the Hanover-Gümmerwald pilot plant's batch
tests (Makinia et al. 2005, Fig. 4; #1630).

Makinia, J., Rosenwinkel, K.-H. & Spering, V. (2005). Long-term simulation of
the activated sludge process at the Hanover-Gümmerwald pilot WWTP. *Water
Res.* 39(8), 1489-1502. doi:10.1016/j.watres.2005.01.023

The figure is a vector drawing in the PDF, so the measured points below and
the authors' simulated lines were read from its drawing commands, not by eye.
The sludge in every test has the composition the Fig. 4 caption gives, as
percentages of the MLSS: Xinorg 16.7, XPP 8.7, XPHA 0.5, XSTO 0.1, XPAO 8.8,
XA 1.7, XH 16.2, XS 0.2, XI 47.1. That composition is Makinia's **model-derived
estimate** (their level-1 steady state, Fig. 2), not a measurement. The
organic part sums to 74.6 %, the plant's measured VSS/TSS of 0.741 (Table 2),
so each organic percentage is VSS, converted to COD with the paper's
VSS/COD of 0.64 (Table 4); ``VSS_PER_COD_ALT`` 0.75 (the ASM3 value) brackets
that reading.

Two parameter sets are run: the shipped defaults (Rieger et al. 2001, with
Koch et al. 2000's ASM3 constants), and Makinia's calibrated set, the
published set ``makinia_2005``: their Table 4 values and the lower temperature
factor of the PAOs' maximum growth rate (1.04 for 1.07) their text gives
(p. 1498). Makinia fitted ``mu_A``, ``K_NH,A``, ``k_h``, ``mu_H``,
``K_O,H`` and ``eta_NO,end,H`` to these same batch tests (Table 3, level 2), so
their set is **source data** here, never independent evidence. The shipped
set was not fitted to these data.

A. **Nitrification (Fig. 4a): the temperature dependence of the specific
   rate, a check of that quantity only.** It is not counted as a validation
   of the model: one narrow pass cannot stand for comparisons that are
   partial or undetermined. Five aerated tests at 10, 16,
   18, 20 and 20 degC, MLSS 2.2-3.0 kg/m3, each started at the NH4 read at
   t = 0. Each test's nitrification rate is the slope of a straight line
   through the NH4 points above 3 g N/m3. The slope of ``ln(rate / MLSS)``
   against temperature is 0.107 /K in the data, with a regression standard
   error of 0.0075 (3 degrees of freedom). The shipped model's slope must lie
   within two standard errors (``SLOPE_BAND``). That is stricter than a 95 %
   interval, which with 3 degrees of freedom is about 3.2 standard errors.

   **This rule and band were set after a prototype had been run**, which had
   shown the shipped model at 0.109. The band comes from the data's own
   scatter, not from the model. The case supports the **temperature
   dependence of nitrification between 10 and 20 degC**, not the
   nitrification rate.

   The batch DO is not stated in the paper, so the case runs at DO 2 and at
   DO 4 and asserts both. The DO, ``mu_A`` and the sludge's nitrifier fraction
   scale every test's rate alike, so they mostly cancel in the slope. Varying
   them one at a time gives a shipped slope of 0.106-0.110 at either DO:
   ``X_A`` ± 20 %, ``K_NH,A`` ± 20 %, the NH4 cut-off at 2 and 5, VSS/COD 0.75,
   and leaving out the two tests with reject water added (initial NH4 41 and
   56). The data's slope over the same cut-offs is 0.107-0.108, and 0.105
   without the reject-water tests.

   **Recorded, not asserted** (``FIG_4A_RECORDED``). The DO changes these
   absolute comparisons enough that none is decided:
   - Makinia's Table 4 values alone reproduced their own simulated lines at
     DO 2 (RMS 0.24-0.84 g N/m3 per test, in a prototype with the DO fixed)
     but not at DO 4 (1.0-2.4); not measured again with the whole set. The
     set's rates are 0.94-1.20 of the measured at DO 2 and 0.98-1.31 at DO 4,
     and its slope is 0.096 and 0.093 (0.084-0.105 over the variations
     above). Its lower PAO temperature factor lets the PAOs take up a little
     more ammonium in the cold tests, which flattens the slope: Table 4's
     values alone give 0.098 and 0.094.
   - The shipped set's rates are 0.73-0.91 of the measured at DO 2 and
     0.81-1.00 at DO 4, against a ±20 % rule.
   - With Rieger's Tüffenwies ``mu_A`` of 1.6 /d (a record only), the rates
     are 0.97-1.45 of the measured at DO 2 and 0.94-1.57 at DO 4, and the
     slope is 0.093 and 0.088: a faster nitrifier runs the warm tests below
     the cut-off sooner, which flattens the slope.

B. **Denitrification (Fig. 4b): nitrate uptake after a dose of settled
   wastewater.** Test 6 is at 21 degC and MLSS 5.3 kg/m3; test 7 is at
   23 degC and MLSS 2.4 kg/m3. Both are anoxic. After a 3 h aerated phase,
   0.15-0.2 dm3 of settled wastewater was added to the reactor (p. 1495). The
   reactor's maximum volume is 2.0 dm3 (p. 1494), which is taken as the
   volume. The dose is the Table 1 wastewater: COD 507 g/m3, of which S_I
   5.4 %, S_S 27.4 %, X_S 38.9 % and X_I 28.3 %.

   These rules were posted on #1630 before any run. A verdict needs the same
   answer at both doses (0.15 and 0.20 dm3) and both conversions (VSS/COD
   0.64 and 0.75); otherwise it is undetermined:
   - **Replication, Makinia's set (source data):** per test, the RMS of the
     model against the authors' simulated line is at most 1.0 g N/m3.
   - **Rate, both sets, one rule:** each test's mean nitrate uptake rate (the
     drop over the test divided by its duration) is within ±20 % of the
     measured.

   Asserted, because these met the rules:
   - Makinia's set replicates test 7.
   - Makinia's set meets the rate rule in both tests.
   - The shipped set meets the rate rule in test 6. This is a **weak check,
     not evidence** for the shipped model (see below), and the module is not
     counted as a validation of ``asm3_biop`` (``NOT_A_MODEL_VALIDATION`` in
     ``tests/unit/test_validation_coverage.py``).

   What test 6 can and cannot detect:
   - It is a weak test of a model that is too fast. The modelled nitrate runs
     out before the last point, so the modelled mean rate cannot exceed 1.08
     times the measured.
   - At MLSS 5.3 kg/m3 the anoxic endogenous and PAO processes carry much of
     the uptake. So ``eta_NO,H`` alone, from 0.2 to 1.6, keeps the ratio
     within 0.92-1.08.
   - It fails when the anoxic processes are slowed together: all the
     ``eta_NO`` factors at a quarter give 0.40-0.50.

   **Recorded, not asserted** (``FIG_4B_RECORDED``):
   - Makinia's set fails to replicate test 6 (RMS 1.02-2.44): the modelled
     nitrate runs out before 4 h, where their line ends near 1 g N/m3.
   - The shipped rate in test 7 is undetermined: 0.74-0.92 of the measured,
     outside ±20 % only at 0.15 dm3 with VSS/COD 0.75.

Fig. 4c (oxygen uptake) is left out: its substrate dose is given only as a
COD/MLSS ratio of about 15:1.

Each batch is a 2 L tank with no flow. In the aerated tests the DO is held by
an open-loop aeration toward the test's DO at a kLa of 1e6 /d, so it sits
within 0.02 g/m3 of the target. Alkalinity is 5 mmol/L, far above
``KHCO_A`` (0.5 mmol/L), and orthophosphate is 5 g P/m3, above every
phosphate affinity.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import Aeration, CSTRUnit, Plant
from aquakin.plant.influent import InfluentSeries

pytestmark = pytest.mark.validation

VOLUME = 0.002  # m3: the 2.0 dm3 batch reactor
KLA_HOLD = 1e6  # 1/d: holds the DO at its target to within 0.02 g/m3
HOURS_PER_DAY = 24.0

#: The Fig. 4 caption's MLSS composition (fraction of MLSS), organic part as VSS.
SLUDGE_VSS = {"XI": 0.471, "XS": 0.002, "XH": 0.162, "XA": 0.017, "XPAO": 0.088}
SLUDGE_STORED_VSS = {"XSTO": 0.001, "XPHA": 0.005}  # VSS/COD 0.6 (Table 1)
SLUDGE_XPP = 0.087  # fraction of MLSS
VSS_PER_COD = 0.64  # Makinia Table 4
VSS_PER_COD_ALT = 0.75  # ASM3
VSS_PER_COD_STORED = 0.6
TSS_PER_P_XPP = 3.23  # the model's iTSS_XPP

#: Settled wastewater (Table 1, after the SRT calibration): COD and fractions.
WASTEWATER_COD = 507.0
WASTEWATER = {"SI": 0.054, "SS": 0.274, "XS": 0.389, "XI": 0.283}

#: Makinia et al. (2005): Table 4 "after calibration" and the text's muPAO
#: temperature factor, loaded as a whole (#1870).
MAKINIA_SET = "makinia_2005"

#: Fig. 4a: (temperature degC, MLSS kg/m3, ((t h, NH4 g N/m3), ...)).
FIG_4A = {
    "at_20C_MLSS_3_0": (20.0, 3.0, ((0.0, 41.1), (0.67, 35.5), (1.0, 29.2), (1.75, 18.8), (2.58, 12.5),
                            (3.08, 9.7), (3.58, 5.0))),
    "at_20C_MLSS_2_9": (20.0, 2.9, ((0.0, 19.3), (0.67, 11.9), (1.0, 9.6), (1.75, 1.8))),
    "at_18C_MLSS_2_7": (18.0, 2.7, ((0.0, 9.0), (0.25, 7.0), (0.5, 5.2), (0.75, 2.9), (1.0, 1.1))),
    "at_16C_MLSS_2_2": (16.0, 2.2, ((0.0, 55.9), (0.17, 55.6), (0.42, 53.7), (0.67, 52.2), (0.92, 52.0),
                            (1.17, 50.7), (1.67, 49.2), (2.17, 47.7), (2.67, 47.4), (3.17, 44.4),
                            (4.0, 39.8), (4.67, 35.9), (5.17, 31.8), (5.67, 30.0))),
    "at_10C_MLSS_2_6": (10.0, 2.6, ((0.0, 10.2), (0.25, 9.2), (0.5, 8.1), (0.75, 7.5), (1.0, 6.7),
                            (1.5, 5.4), (1.75, 4.6), (2.0, 3.7), (2.25, 2.9), (2.5, 2.2), (2.75, 1.4))),
}

#: Fig. 4b: (temperature degC, MLSS kg/m3, ((t h, NO3 measured, NO3 on the
#: authors' simulated line), ...)).
FIG_4B = {
    "test_6": (21.0, 5.3, ((0.0, 21.3, 21.34), (0.17, 17.0, 18.23), (0.33, 16.7, 16.8),
                           (0.5, 15.8, 15.47), (0.67, 14.2, 14.36), (0.83, 14.0, 13.43),
                           (1.0, 13.0, 12.51), (1.33, 10.9, 10.83), (1.67, 9.7, 9.29),
                           (2.0, 8.4, 7.9), (2.33, 7.2, 6.65), (2.83, 5.5, 4.89),
                           (3.17, 4.1, 3.79), (3.67, 2.4, 2.36), (4.0, 1.5, 1.52))),
    "test_7": (23.0, 2.4, ((0.0, 20.6, 21.98), (0.17, 19.2, 19.15), (0.34, 17.7, 17.59),
                           (0.5, 16.3, 16.49), (0.67, 16.3, 15.45), (0.83, 14.8, 14.63),
                           (1.0, 14.1, 13.83), (1.17, 13.4, 13.1), (1.33, 13.1, 12.49),
                           (1.5, 11.7, 11.88), (1.67, 11.4, 11.34))),
}
NUR_DOSES = (0.15 / 2.0, 0.20 / 2.0)  # dm3 of wastewater per dm3 of reactor
#: NH4 at the start of the anoxic phase (after 3 h of nitrification; not
#: given): low but enough for growth.
NUR_NH4 = 2.0

SLOPE_MEASURED = 0.107  # 1/K
SLOPE_SE = 0.0075
SLOPE_BAND = (SLOPE_MEASURED - 2 * SLOPE_SE, SLOPE_MEASURED + 2 * SLOPE_SE)
RATE_CUTOFF = 3.0  # g N/m3: rates are fitted through the points above it
DOS = (2.0, 4.0)  # g O2/m3: the batch DO is not stated
RATE_TOL = 0.20
REPLICATION_RMS = 1.0  # g N/m3

FIG_4A_RECORDED = {
    "makinia_table_4_vs_their_lines_rms": {"DO 2": (0.24, 0.84), "DO 4": (1.0, 2.4)},
    "makinia_rate_over_measured": {"DO 2": (0.94, 1.20), "DO 4": (0.98, 1.31)},
    "makinia_slope": {"DO 2": 0.096, "DO 4": 0.093, "variations": (0.084, 0.105)},
    "shipped_rate_over_measured": {"DO 2": (0.73, 0.91), "DO 4": (0.81, 1.00)},
    "shipped_slope": {"DO 2": 0.109, "DO 4": 0.108, "variations": (0.106, 0.110)},
    "tueffenwies_muA_1.6_rate_over_measured": {"DO 2": (0.97, 1.45), "DO 4": (0.94, 1.57)},
    "tueffenwies_muA_1.6_slope": {"DO 2": 0.093, "DO 4": 0.088},
}
FIG_4B_RECORDED = {
    "makinia_test_6_replication_rms": (1.02, 2.44),
    "shipped_test_7_rate_over_measured": (0.74, 0.92),
}


def makinia_model():
    """``asm3_biop`` with Makinia's whole published set."""
    return aquakin.load_model("asm3_biop", parameter_set=MAKINIA_SET)


def sludge(model, mlss, vss_per_cod=VSS_PER_COD):
    """The Fig. 4 caption's sludge at ``mlss`` (kg/m3), as model concentrations
    in a dict (g COD/m3, g P/m3 for XPP, g TSS/m3 for XTSS)."""
    tss = mlss * 1000.0
    c = {k: f * tss / vss_per_cod for k, f in SLUDGE_VSS.items()}
    c.update({k: f * tss / VSS_PER_COD_STORED for k, f in SLUDGE_STORED_VSS.items()})
    c["XPP"] = SLUDGE_XPP * tss / TSS_PER_P_XPP
    c["XTSS"] = tss
    return c


def batch_start(model, mlss, *, vss_per_cod=VSS_PER_COD, dose=0.0, **solutes):
    """The batch's starting state: the sludge, a ``dose`` of settled
    wastewater (volume fraction) and the given solutes, with non-limiting
    alkalinity and phosphate."""
    c = dict.fromkeys(model.species, 0.0)
    c.update(sludge(model, mlss, vss_per_cod))
    for k, f in WASTEWATER.items():
        c[k] += dose * f * WASTEWATER_COD
    c.update({"SHCO": 0.005, "SPO4": 5.0, **solutes})
    return model.concentrations(c)


def nitrification_runs(model, overrides, do, vss_per_cod=VSS_PER_COD):
    """Every Fig. 4a test in one plant of aerated 2 L tanks held at ``do``;
    returns ``{test: modelled NH4 at the measured times}``."""
    plant = Plant("makinia_fig_4a", time_unit="d")
    starts = {}
    for name, (T, mlss, points) in FIG_4A.items():
        plant.add_unit(
            CSTRUnit(
                name=name,
                model=model,
                volume=VOLUME,
                input_port_names=["inlet"],
                conditions={"T": 273.15 + T},
                aeration=Aeration(kla=KLA_HOLD, do_sat=do),
            )
        )
        C0 = batch_start(model, mlss, vss_per_cod=vss_per_cod, SO=do, SNH4=points[0][1], SNO=5.0)
        plant.add_influent(
            f"{name}_feed",
            InfluentSeries(t=jnp.asarray([0.0, 1.0]), Q=jnp.zeros(2), C=jnp.tile(C0, (2, 1)), model=model),
            to=f"{name}.inlet",
        )
        starts[name] = C0
    params = plant.default_parameters()
    for key, value in overrides.items():
        params = params.at[plant.parameter_index(f"{model.name}.{key}")].set(value)
    t_h = np.arange(0.0, 6.0 + 1e-9, 1.0 / 12.0)
    sol = plant.solve(
        (0.0, t_h[-1] / HOURS_PER_DAY),
        t_eval=jnp.asarray(t_h / HOURS_PER_DAY),
        params=params,
        y0=plant.initial_state(starts),
        rtol=1e-7,
    )
    out = {}
    for name, (_, _, points) in FIG_4A.items():
        do_run = np.asarray(sol.C_named(name, "SO"))
        assert np.abs(do_run - do).max() < 0.02  # the DO is held
        times = np.array([p[0] for p in points])
        out[name] = np.interp(times, t_h, np.asarray(sol.C_named(name, "SNH4")))
    return out


def nitrification_rate(times, nh4):
    """g N/m3/h: the slope of a straight line through the points above
    ``RATE_CUTOFF``."""
    keep = nh4 > RATE_CUTOFF
    return -np.polyfit(times[keep], nh4[keep], 1)[0]


def temperature_slope(series):
    """1/K: the slope of ``ln(rate / MLSS)`` against temperature over the
    Fig. 4a tests, ``series`` giving each test's NH4 at its measured times."""
    temps, logs = [], []
    for name, (T, mlss, points) in FIG_4A.items():
        times = np.array([p[0] for p in points])
        temps.append(T)
        logs.append(np.log(nitrification_rate(times, np.asarray(series[name])) / mlss))
    return np.polyfit(temps, logs, 1)[0]


def denitrification_run(model, overrides, test, dose, vss_per_cod):
    """The modelled NO3 at the measured times of a Fig. 4b test (anoxic)."""
    T, mlss, points = FIG_4B[test]
    times = np.array([p[0] for p in points])
    C0 = batch_start(model, mlss, vss_per_cod=vss_per_cod, dose=dose, SNO=points[0][1], SNH4=NUR_NH4)
    reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(T=273.15 + T))
    sol = reactor.solve(
        C0,
        (0.0, times[-1] / HOURS_PER_DAY),
        t_eval=jnp.asarray(times / HOURS_PER_DAY),
        params=model.parameter_values(overrides),
    )
    return np.asarray(sol.C[:, model.species_index["SNO"]]).ravel()


def nur_ratio(test, modelled):
    """The modelled mean nitrate uptake rate over the test over the measured."""
    points = FIG_4B[test][2]
    measured = points[0][1] - points[-1][1]
    return (modelled[0] - modelled[-1]) / measured


def replication_rms(test, modelled):
    """g N/m3: the RMS of the model against the authors' simulated line."""
    line = np.array([p[2] for p in FIG_4B[test][2]])
    return float(np.sqrt(np.mean((modelled - line) ** 2)))


def test_measured_temperature_slope_is_the_one_the_band_is_built_on():
    """The band's centre and standard error are the regression of the
    measured points, under the same rate rule the model is held to."""
    series = {name: np.array([p[1] for p in points]) for name, (_, _, points) in FIG_4A.items()}
    temps = [T for T, _, _ in FIG_4A.values()]
    logs = []
    for name, (_, mlss, points) in FIG_4A.items():
        times = np.array([p[0] for p in points])
        logs.append(np.log(nitrification_rate(times, series[name]) / mlss))
    coef, residual, *_ = np.polyfit(temps, logs, 1, full=True)
    design = np.vstack([temps, np.ones(len(temps))]).T
    se = np.sqrt(residual[0] / (len(temps) - 2) * np.linalg.inv(design.T @ design)[0, 0])
    assert temperature_slope(series) == pytest.approx(SLOPE_MEASURED, abs=5e-4)
    assert se == pytest.approx(SLOPE_SE, abs=1e-4)


@pytest.mark.parametrize("do", DOS)
def test_shipped_nitrification_temperature_slope_matches_the_measured(do):
    """The shipped model's specific nitrification rate rises with temperature
    as the measured one does, between 10 and 20 degC, at either DO."""
    model = aquakin.load_model("asm3_biop")
    slope = temperature_slope(nitrification_runs(model, {}, do))
    assert SLOPE_BAND[0] <= slope <= SLOPE_BAND[1], slope


@pytest.fixture(scope="module")
def nur():
    """Every Fig. 4b run: ``{(set, test, dose, vss_per_cod): NO3 series}``."""
    runs = {}
    for label, model in (("makinia", makinia_model()), ("shipped", aquakin.load_model("asm3_biop"))):
        for test in FIG_4B:
            for dose in NUR_DOSES:
                for vss in (VSS_PER_COD, VSS_PER_COD_ALT):
                    runs[(label, test, dose, vss)] = denitrification_run(model, {}, test, dose, vss)
    return runs


def _over_doses_and_conversions(nur, label, test, measure):
    return [measure(test, nur[(label, test, d, v)]) for d in NUR_DOSES for v in (VSS_PER_COD, VSS_PER_COD_ALT)]


def test_makinia_set_replicates_their_test_7_line(nur):
    """Source data: Makinia's set reproduces their own test 7 line at both
    doses and both conversions. (Test 6 does not: ``FIG_4B_RECORDED``.)"""
    rms = _over_doses_and_conversions(nur, "makinia", "test_7", replication_rms)
    assert max(rms) <= REPLICATION_RMS, rms


@pytest.mark.parametrize("test", sorted(FIG_4B))
def test_makinia_set_nitrate_uptake_rate_matches_the_measured(nur, test):
    """Source data: Makinia's set takes up nitrate at the measured mean rate,
    within ``RATE_TOL``, at both doses and both conversions."""
    ratios = _over_doses_and_conversions(nur, "makinia", test, nur_ratio)
    assert all(abs(r - 1.0) <= RATE_TOL for r in ratios), ratios


def test_shipped_nitrate_uptake_rate_at_21c_matches_the_measured(nur):
    """A weak check, not evidence: the shipped model takes up nitrate at the
    measured mean rate of test 6, within ``RATE_TOL``, at both doses and both
    conversions. It cannot fail a model that is too fast, and it does not
    respond to ``eta_NO,H`` alone (module docstring). (Test 7 is undetermined:
    ``FIG_4B_RECORDED``.)"""
    ratios = _over_doses_and_conversions(nur, "shipped", "test_6", nur_ratio)
    assert all(abs(r - 1.0) <= RATE_TOL for r in ratios), ratios
