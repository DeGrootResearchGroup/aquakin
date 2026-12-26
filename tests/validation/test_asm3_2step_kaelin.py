"""Validation: the shipped ``asm3_2step`` against the batch tests of Kaelin et
al. (2009), the paper the model implements.

Two sets of measurements are reproduced:

- **Net growth rate against temperature** (Sections 3.2 and 4.3, Table 5 and
  Fig. 3, p. 1686). Diluted activated sludge was incubated in an aerated,
  temperature- and pH-controlled batch reactor with ammonium (for the AOB) or
  nitrite (for the NOB) dosed continuously, and the net growth rate
  ``mu - b`` was read from the exponential accumulation of the product over
  several days, at 8 to 30 degC. The batch here is a single aerated tank of the
  shipped model with no flow, seeded with a small inoculum of the one
  population, its substrate far above saturation and its oxygen held by the
  tank's controller; the net growth rate is the exponential rate of the
  product's accumulation, which is what the paper fitted.
- **The nitrite peak during denitrification** (Section 3.3, Fig. 4, p. 1688).
  Nitrate was dosed to an anoxic tank of pilot-plant sludge with and without
  acetate, and nitrate and nitrite were measured for 0.1 to 0.25 d. The
  heterotroph concentration is not given, so it is fitted to the nitrate series
  of each panel; the nitrite series, which the fit does not see, is the
  prediction compared with the data.

Fig. 4 shows the paper's batch fit of the anoxic reduction factors
(``etaH_NO3`` / ``etaH_NO2`` = 0.16 / 0.16 with substrate, ``etaH_end_NO3`` /
``etaH_end_NO2`` = 0.48 / 0.68 without), which differ from the pilot-plant
values the model ships (Table 7: 0.15 / 0.25 and 0.25 / 0.70). The Fig. 4
check runs the paper's batch-fit set, as the paper itself does for that figure:
it validates the two-step structure (how the factors split the electron flow
between the two steps), not the shipped factors.

With the shipped defaults (heterotrophs fitted the same way), the nitrite peak
at the sampling times is 1.53 against 4.50 g N/m3 measured with acetate, and
0.51 against 2.51 without substrate: not asserted, since it misses.

Each set-up is a plain function (``build_growth_batch``, ``net_growth_rate``,
``build_anoxic_batch``, ``fit_panel``) that runs outside pytest; the fixtures
only wrap them.

References
----------
Kaelin, D., Manser, R., Rieger, L., Eugster, J., Rottermann, K. & Siegrist, H.
(2009). Extension of ASM3 for two-step nitrification and denitrification and
its calibration and validation with batch tests and pilot scale data. Water
Research 43(6), 1680-1692.
"""

import math

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize_scalar

import aquakin
from aquakin.plant import Aeration, CSTRUnit, Plant, oxygen_saturation
from aquakin.plant.influent import InfluentSeries
from tests.helpers import published_values, with_solids_state

pytestmark = pytest.mark.validation

# --- Net growth rate against temperature (Table 5, Fig. 3) -------------------

#: Kaelin et al. (2009), Table 5 (p. 1686): net growth rate at 20 degC
#: (mean, s.d.; 1/d). Its relative s.d. is applied to every Fig. 3 point, since
#: the paper gives the scatter only at 20 degC.
TABLE_5 = {"AOB": (0.47, 0.13), "NOB": (0.46, 0.08)}

#: Kaelin et al. (2009), Fig. 3 (p. 1686): net growth rate (1/d) against
#: temperature (degC), AOB black circles, NOB grey diamonds, digitized from the
#: figure (rendered at 400 dpi; grid lines located to 1 px, 1 px = 0.0033 1/d).
#: The markers overlap at 8 to 20 degC, so a centre is read to about
#: +/- 0.02 1/d: ``DIGITIZING`` below.
FIG_3 = {
    "AOB": {8: 0.12, 10: 0.14, 15: 0.26, 20: 0.48, 25: 0.86, 30: 1.56},
    "NOB": {8: 0.17, 10: 0.21, 15: 0.32, 20: 0.47, 25: 0.68, 30: 1.01},
}
DIGITIZING = 0.03  # 1/d: the reading error above, rounded up

#: Per population: its biomass, the product whose accumulation is followed, and
#: the dosed substrate at the start (g N/m3). The NOB test also needs ammonium,
#: the N source of NOB growth in the model (Table 1, process 17), as diluted
#: activated sludge supplies it.
POPULATIONS = {
    "AOB": {"biomass": "XAOB", "product": "SNO2", "start": {"SNH4": 100.0}},
    "NOB": {"biomass": "XNOB", "product": "SNO3", "start": {"SNO2": 100.0, "SNH4": 5.0}},
}
INOCULUM = 0.1  # g COD/m3: small, so the dosed substrate stays far above saturation
#: kmol/m3: the reactor's pH was held by acid and base dosing (Section 3.2), so
#: alkalinity, the model's stand-in for pH, does not limit growth.
ALKALINITY = 0.05


def build_growth_batch(model):
    """A 7.5 L aerated tank of ``model`` with no flow (Section 3.2), its oxygen
    held by a controller tuned for a laboratory reactor's high kLa;
    temperature and the oxygen setpoint are plant parameters, so one compiled
    solve serves every case."""
    zero = dict.fromkeys(model.species, 0.0)
    plant = Plant("kaelin_growth_batch", time_unit="d")
    plant.add_unit(
        CSTRUnit(
            name="tank",
            model=model,
            volume=7.5e-3,
            input_port_names=["inlet"],
            conditions={"T": 293.15},
            # do_sat above every setpoint, so the controller can hold it.
            aeration=Aeration(
                species="SO2",
                do_setpoint=9.0,
                do_sat=20.0,
                kla_max=1e5,
                kla_offset=3000.0,
                Kp=2000.0,
                Ti=1e-4,
                Tt=5e-5,
            ),
        )
    )
    no_feed = model.concentrations({**zero, "SALK": ALKALINITY})
    plant.add_influent(
        "feed",
        InfluentSeries(
            t=jnp.asarray([0.0, 100.0]),
            Q=jnp.zeros(2),
            C=jnp.tile(no_feed, (2, 1)),
            model=model,
        ),
        to="tank.inlet",
    )
    return plant


@pytest.fixture(scope="module")
def growth_batch(asm3_2step):
    """The aerated growth batch of the shipped model."""
    return build_growth_batch(asm3_2step)


def net_growth_rate(plant, model, population, t_celsius):
    """The exponential rate (1/d) of the product's accumulation in the
    aerated batch, with the dissolved oxygen held at air saturation.

    The product's accumulation rate is proportional to the biomass, which grows
    as ``exp((mu - b) t)``, so the ratio of the product formed in two windows
    of equal length gives ``mu - b``. The run lasts about two e-foldings of the
    measured rate, over which the dosed substrate stays saturating.
    """
    spec = POPULATIONS[population]
    T = 273.15 + t_celsius
    do = float(oxygen_saturation(T))
    names = plant.parameter_names()
    params = plant.default_parameters()
    params = params.at[names.index("tank.T")].set(T)
    params = params.at[names.index("tank_aeration.setpoint")].set(do)
    zero = dict.fromkeys(model.species, 0.0)
    C0 = with_solids_state(model, model.concentrations(
        {**zero, "SALK": ALKALINITY, "SO2": do, spec["biomass"]: INOCULUM, **spec["start"]}
    ))
    t_end = 2.0 / FIG_3[population][t_celsius]
    sol = plant.solve(
        t_span=(0.0, t_end),
        t_eval=jnp.linspace(0.0, t_end, 5),
        y0=plant.initial_state({"tank": C0}),
        params=params,
        rtol=1e-8,
        atol=1e-10,
    )
    # The controller holds the oxygen at saturation throughout.
    np.testing.assert_allclose(np.asarray(sol.C_named("tank", "SO2")), do, rtol=1e-6)
    product = np.asarray(sol.C_named("tank", spec["product"]))
    first, last = product[1] - product[0], product[4] - product[3]
    return math.log(last / first) / (0.75 * t_end)


@pytest.mark.validates("asm3_2step", source="Kaelin et al. 2009, Table 5 and Fig. 3", against="source_data", parameters="shipped")
@pytest.mark.parametrize("population", sorted(POPULATIONS))
@pytest.mark.parametrize("t_celsius", sorted(FIG_3["AOB"]))
def test_net_growth_rate_matches_fig_3(growth_batch, asm3_2step, population, t_celsius):
    """The modelled net growth rate at each Fig. 3 temperature, with oxygen at
    air saturation (the batch was aerated; the paper gives no setpoint), is
    within twice the Table 5 relative s.d. of the measured point, plus the
    digitizing error.

    Oxygen at air saturation is the highest the aerated batch can reach, so it
    gives the model's highest net growth rate: the shipped AOB sit 1.4 to 1.5
    times above the measured points at every temperature (about 1.6 s.d.),
    within the tolerance; the NOB 0.8 to 0.9 times.
    """
    measured = FIG_3[population][t_celsius]
    mean, sd = TABLE_5[population]
    modelled = net_growth_rate(growth_batch, asm3_2step, population, t_celsius)
    # Two s.d. of the 20 degC measurement, relative (AOB 28 %, NOB 17 %), and
    # the digitizing error of the figure.
    tolerance = 2.0 * (sd / mean) * measured + DIGITIZING
    assert abs(modelled - measured) <= tolerance


# --- The nitrite peak during denitrification (Fig. 4) ------------------------

#: Kaelin et al. (2009), Fig. 4 (p. 1688): nitrate (filled) and nitrite (open)
#: in g N/m3 against time in d, digitized from the figure (400 dpi; markers
#: located by their centroids, axes by their tick and frame lines, to about
#: +/- 0.05 g N/m3 and +/- 0.0005 d). The nitrite markers at the end of the
#: left panel sit on the axis and read as 0.
FIG_4 = {
    "with_acetate": {
        "NO3": [
            (0.0, 12.00), (0.0069, 10.39), (0.0139, 8.31), (0.0207, 6.58),
            (0.0278, 4.50), (0.0346, 3.17), (0.0416, 1.38), (0.0487, 0.26),
            (0.0555, 0.26), (0.0625, 0.22), (0.0693, 0.23), (0.0763, 0.22),
            (0.0902, 0.17),
        ],
        "NO2": [
            (0.0, 0.87), (0.0069, 1.50), (0.0140, 2.19), (0.0208, 2.77),
            (0.0278, 3.58), (0.0346, 3.86), (0.0416, 4.50), (0.0487, 4.21),
            (0.0555, 2.65), (0.0625, 1.39), (0.0693, 0.0), (0.0763, 0.0),
            (0.0902, 0.0),
        ],
    },
    "without_substrate": {
        "NO3": [
            (0.0, 9.01), (0.0141, 7.80), (0.0344, 6.29), (0.0553, 4.78),
            (0.0763, 3.49), (0.1175, 1.31), (0.1588, 0.37), (0.2420, 0.02),
        ],
        "NO2": [
            (0.0, 0.51), (0.0141, 0.86), (0.0344, 1.31), (0.0553, 1.79),
            (0.0763, 1.97), (0.1175, 2.51), (0.1588, 1.71), (0.2378, 0.0),
        ],
    },
}

#: The paper's batch fit of the reduction factors (the set ``kaelin_2009_batch``).
_BATCH_FIT = published_values("asm3_2step", "kaelin_2009_batch")

#: Per panel: the readily biodegradable COD dosed (Section 3.3: acetate to
#: 200-250 g COD/m3, the midpoint; none in the endogenous test, where "Ss, Xs
#: or XSTO were very low", Section 4.4), the run length, and the paper's batch
#: fit of the reduction factors that Fig. 4 plots in bold.
PANELS = {
    "with_acetate": {
        "SS": 225.0,
        "t_end": 0.1,
        "eta": {k: _BATCH_FIT[k] for k in ("etaH_NO3", "etaH_NO2")},
    },
    "without_substrate": {
        "SS": 0.0,
        "t_end": 0.3,
        "eta": {k: _BATCH_FIT[k] for k in ("etaH_end_NO3", "etaH_end_NO2")},
    },
}

#: g N/m3: the paper's own best-fit curve misses individual nitrite points by
#: up to 0.35 g N/m3 (Fig. 4 left, 0.007-0.021 d, read from the figure); twice
#: that is the tolerance on the peak height.
PEAK_TOLERANCE = 0.7


def build_anoxic_batch(model):
    """An anoxic batch of ``model`` (aeration off, Section 3.3). The
    temperature of the tests is not given; 20 degC is the model's reference,
    and the fitted heterotroph concentration absorbs it, since the nitrate
    and nitrite rates scale with the same rate constants."""
    return aquakin.BatchReactor(
        model,
        aquakin.SpatialConditions.uniform(T=293.15),
        settings=aquakin.SolverSettings(rtol=1e-8),
    )


@pytest.fixture(scope="module")
def anoxic_batch(asm3_2step):
    """The anoxic batch of the shipped model."""
    return build_anoxic_batch(asm3_2step)


def denitrification(reactor, panel, x_h, eta=None):
    """Nitrate and nitrite against time for one panel at heterotroph
    concentration ``x_h`` (g COD/m3), with the reduction factors ``eta``
    (a name -> value mapping over the model's defaults; ``None`` is the
    paper's batch fit for the panel, ``{}`` the shipped defaults)."""
    model = reactor.model
    spec = PANELS[panel]
    eta = spec["eta"] if eta is None else eta
    params = model.default_parameters()
    for name, value in eta.items():
        params = params.at[model.param_index[name]].set(value)
    zero = dict.fromkeys(model.species, 0.0)
    C0 = with_solids_state(model, model.concentrations(
        {
            **zero,
            "SALK": 0.005,
            "SNH4": 20.0,  # sludge ammonium, saturating the heterotrophs' N uptake
            "SNO3": FIG_4[panel]["NO3"][0][1],
            "SNO2": FIG_4[panel]["NO2"][0][1],
            "SS": spec["SS"],
            "XH": x_h,
        }
    ))
    t = jnp.linspace(0.0, spec["t_end"], 601)
    sol = reactor.solve(C0, (0.0, spec["t_end"]), t_eval=t, params=params)
    return np.asarray(sol.t), np.asarray(sol.C_named("SNO3")), np.asarray(sol.C_named("SNO2"))


def fit_panel(reactor, panel, eta=None):
    """Fit the heterotroph concentration of one panel to its nitrate series by
    least squares, with the reduction factors ``eta`` (as in
    ``denitrification``). Returns the fitted concentration (g COD/m3), the
    sum of squared nitrate residuals, and the modelled time, nitrate and
    nitrite at the fit."""
    t_data, no3_data = np.array(FIG_4[panel]["NO3"]).T

    def loss(log_x_h):
        t, no3, _ = denitrification(reactor, panel, math.exp(log_x_h), eta)
        return float(np.sum((np.interp(t_data, t, no3) - no3_data) ** 2))

    fit = minimize_scalar(
        loss, bounds=(math.log(50.0), math.log(20000.0)), method="bounded",
        options={"xatol": 1e-4},
    )
    x_h = math.exp(fit.x)
    return x_h, fit.fun, denitrification(reactor, panel, x_h, eta)


@pytest.fixture(scope="module", params=sorted(PANELS))
def fitted_panel(request, anoxic_batch):
    """The panel and its fit with the paper's batch-fit factors."""
    return (request.param, *fit_panel(anoxic_batch, request.param))


def test_nitrate_fit_reproduces_the_nitrate_series(fitted_panel):
    """The fitted heterotroph concentration reproduces the measured nitrate to
    a root-mean-square of 0.25 g N/m3 (the nitrate points scatter about the
    paper's own best fit by up to about 0.3 g N/m3, Fig. 4), and lies within
    the 200-2,000 g COD/m3 a pilot-plant sludge of 1,900-2,300 g TS/m3 (Table
    8) can hold as heterotrophs."""
    panel, x_h, sum_sq, _ = fitted_panel
    n = len(FIG_4[panel]["NO3"])
    assert math.sqrt(sum_sq / n) < 0.25
    assert 200.0 < x_h < 2000.0


@pytest.mark.validates("asm3_2step", source="Kaelin et al. 2009, Fig. 4", against="source_data", parameters="published")
def test_nitrite_peak_matches_fig_4(fitted_panel):
    """With the heterotrophs fitted to nitrate only, the modelled nitrite peak
    (at the sampling times) is within ``PEAK_TOLERANCE`` of the measured peak,
    and is reached at the same sample or the one next to it."""
    panel, _, _, (t, _, no2) = fitted_panel
    t_data, no2_data = np.array(FIG_4[panel]["NO2"]).T
    modelled = np.interp(t_data, t, no2)
    assert abs(modelled.max() - no2_data.max()) <= PEAK_TOLERANCE
    assert abs(int(modelled.argmax()) - int(no2_data.argmax())) <= 1
