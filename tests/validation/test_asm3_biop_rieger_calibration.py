"""``asm3_biop`` against the anaerobic phase of Rieger et al.'s (2001) Fig. 3:
a calibration check, **not a validation**, because the shipped model misses.

Rieger, Koch, Kühni, Gujer & Siegrist (2001) Fig. 3 (p. 3894) shows two
batch tests of Neugut sludge (week 49 of 1997): acetate at about 0.044 d, an
anaerobic phase to 0.25 d, then aeration (batch A) or nitrate (batch B). The
caption gives the total COD (4056 g COD/m3), the filtered COD before the dose
(12 g COD/m3) and the fitted PAO state: ``X_PAO,ini`` = 404 g COD/m3 and
``X_PP,ini`` = 31.4 g P/m3. The shipped ``asm3_biop`` carries Rieger's own
PAO constants (his Table 4), so it is the paper's model and set.

**The shipped model misses the anaerobic phase.** With the dose taken from the
first measured filtered COD after it (100 g COD/m3), it releases phosphate at
460 g P/m3/d at 20 °C (334 at 12 °C; the batch temperature is not reported)
against about 240 measured. The measurements are consistent with each other:
the filtered-COD uptake (720 g COD/m3/d) times Rieger's YPO4 (0.35) is 250.
By 0.25 d the model has released 31 g P/m3, nearly all of the poly-P, against
23.4 measured. Its RMS misfit is 5.8 times the scatter of the measurements
about Rieger's own curve for phosphate and 11.6 times for filtered COD.
Rieger's plotted simulation levels off at 20.5 g P/m3 with about 11 g P/m3 of
poly-P and 40 g COD/m3 of filtered COD left, which his Table 3 rate for PHA
storage cannot do with the alkalinity in excess. The aerobic and anoxic
uptake phases are not tested: across the unreported heterotroph biomass,
slowly degradable COD and temperature, the misfit ranges from -7 to +25 g P/m3.

**Calibration check.** ``aquakin.calibrate`` fits kinetic parameters of the
PAO storage to the same anaerobic data, to show whether the model can match
it. The candidates (qPHA, KPP_PAO, YPO4, KSS_PAO, KHCO_PAO) were ranked with
``aquakin.fisher_information`` and ``aquakin.identifiability``; the
identifiable triple is qPHA, YPO4 and KSS_PAO (collinearity index 8.7). Each
is bounded by the range from ASM2d's value to Rieger's (his Table 4, which
lists both: qPHA 3-6 /d, YPO4 0.35-0.40 g P/g COD, KSS_PAO 4-10 g COD/m3),
halved and doubled. The likelihood is Gaussian with the authors' scatter as
sigma: 1.5 g P/m3 and 1.7 g COD/m3, the RMS of the measured points about
Rieger's curve, read off the figure. The standard deviations are widened by the
misfit (``fit_uncertainty``), which is larger than that scatter. The test runs at 20 °C, and no
slowly degradable COD is assumed, since hydrolysis would only add substrate.

- qPHA alone reaches the filtered COD (1.35 times the scatter) at
  2.98 ± 0.13 /d, inside its range and equal to ASM2d's 3 /d (Rieger: 6).
  It falls short on the phosphate (1.65 times, against 1.5): the release is
  right early and 3.9 g P/m3 high at 0.25 d, where Rieger's own curve is
  2.9 low.
- qPHA, YPO4 and KSS_PAO reach both (1.10 and 1.29 times) only with KSS_PAO
  on the upper bound of its range.

So the initial release rate is parametric (qPHA about half the shipped value,
or a batch well below 20 °C). The levelling-off by 0.25 d is not reached
within the tolerance with the PHA-storage parameters in their published
ranges, though qPHA alone comes close. It points to a state the paper does
not report, or to a process the model lacks; it is not asserted.

About 30 seconds.

References
----------
Rieger, L., Koch, G., Kühni, M., Gujer, W. & Siegrist, H. (2001). The EAWAG
Bio-P module for activated sludge model No. 3. Water Research 35(16),
3887-3903. doi:10.1016/S0043-1354(01)00110-5
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from tests.validation.fit_uncertainty import assert_recorded

pytestmark = pytest.mark.validation

#: Rieger et al. (2001) Fig. 3 (p. 3894), digitized at 400 dpi by eye on the
#: marker centres (about ±0.5 g P/m3, ±2 g COD/m3 and ±0.5 g N/m3); d and the
#: species' units. Batch A is the aerobic, batch B the anoxic P uptake.
PO4_A = [
    (0.045, 0.0), (0.0915, 11.2), (0.124, 15.5), (0.165, 18.2), (0.2475, 23.4),
    (0.2528, 30.9), (0.2915, 20.2), (0.333, 14.2), (0.373, 9.2), (0.4155, 7.4),
    (0.4555, 6.1),
]
PO4_B = [
    (0.045, 0.0), (0.2475, 22.5), (0.2516, 32.7), (0.289, 25.1), (0.332, 22.1),
    (0.373, 17.2), (0.457, 13.0), (0.497, 10.6),
]
SCOD_A = [
    (0.0427, 12.5), (0.0506, 109.5), (0.0909, 80.4), (0.1256, 65.5), (0.168, 52.7),
    (0.254, 38.2), (0.294, 20.2), (0.333, 9.9), (0.376, 14.3), (0.417, 11.0),
    (0.459, 12.7), (0.5, 15.4),
]
SCOD_B = [
    (0.0427, 25.7), (0.0463, 111.4), (0.083, 82.9), (0.1256, 63.5), (0.168, 55.8),
    (0.208, 48.8), (0.25, 41.8), (0.293, 18.9), (0.334, 14.9), (0.376, 13.4),
    (0.417, 15.8), (0.459, 16.0), (0.5, 14.9),
]
NOX_B = [
    (0.252, 30.4), (0.2905, 24.6), (0.332, 23.2), (0.374, 19.4), (0.416, 18.5),
    (0.459, 16.7), (0.5, 14.9),
]

#: The dose time (d) and the filtered COD it brings (the first measurement
#: after it less the 12 g COD/m3 before).
DOSE_TIME = 0.044
DOSE = 100.0
#: The anaerobic points the check is judged on: batch A's phosphate and
#: filtered COD from 0.005 d after the dose (the sample at the dose itself
#: only repeats the start) to 0.25 d. Batch B's coincide with them.
ANAEROBIC_PO4 = [p for p in PO4_A if DOSE_TIME + 0.005 < p[0] < 0.25]
ANAEROBIC_SCOD = [p for p in SCOD_A if DOSE_TIME + 0.005 < p[0] < 0.25]
#: The authors' scatter about their own curve (g P/m3, g COD/m3).
SIGMA = (1.5, 1.7)
#: Rieger Table 4: ASM2d's value to his, halved and doubled.
BOUNDS = {"qPHA": (1.5, 12.0), "YPO4": (0.175, 0.8), "KSS_PAO": (2.0, 20.0)}
#: What ``calibration_check`` gives: (value, standard deviation widened by the
#: misfit, ``fit_uncertainty``) and
#: the RMS of phosphate and filtered COD as multiples of ``SIGMA``.
CALIBRATED = {
    ("qPHA",): {"qPHA": (2.984, 0.128), "rms_ratio": (1.65, 1.35)},
    ("qPHA", "YPO4", "KSS_PAO"): {
        "qPHA": (3.345, 0.123), "YPO4": (0.319, 0.022), "KSS_PAO": (20.0, None),
        "rms_ratio": (1.10, 1.29),
    },
}
#: The shipped defaults' RMS ratios (not asserted: they miss).
SHIPPED_RMS_RATIO = (5.76, 11.58)


def anaerobic_start(model):
    """The state just after the dose: Rieger's PAO and poly-P, the filtered
    COD before the dose as inert, the dose, alkalinity in excess, no slowly
    degradable COD and the rest of the 4056 g COD/m3 as heterotrophs and
    inert solids."""
    zero = dict.fromkeys(model.species, 0.0)
    return model.concentrations({
        **zero, "XPAO": 404.0, "XPP": 31.4, "SI": 12.0, "SS": DOSE, "SNH4": 20.0,
        "SHCO": 0.005, "XH": 1500.0, "XI": 4056.0 - 404.0 - 12.0 - DOSE - 1500.0,
    })


def _observed(model):
    """The observation times (from the dose) and the (phosphate, filtered COD)
    matrix, NaN where a quantity was not measured."""
    times = sorted({t for t, _ in ANAEROBIC_PO4} | {t for t, _ in ANAEROBIC_SCOD})
    obs = np.full((len(times), 2), np.nan)
    for column, series in enumerate((ANAEROBIC_PO4, ANAEROBIC_SCOD)):
        for t, value in series:
            obs[times.index(t), column] = value
    ix = model.species_index

    def output(C, params):
        return jnp.stack([C[ix["SPO4"]], C[ix["SS"]] + C[ix["SI"]]])

    return np.asarray(times) - DOSE_TIME, obs, output


def anaerobic_course(model, params, t):
    """Phosphate (g P/m3) and filtered COD (g COD/m3) at ``t``, d after the
    dose, one row per time."""
    _, _, output = _observed(model)
    reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(1, T=293.15))
    sol = reactor.solve(anaerobic_start(model), (0.0, float(t[-1])), jnp.asarray(np.r_[0.0, t]), params=params)
    return np.asarray(jax.vmap(lambda c: output(c, params))(sol.C[1:]))


def rms_ratios(model, params):
    """The RMS misfit of phosphate and filtered COD at ``params``, as
    multiples of ``SIGMA``."""
    t, obs, _ = _observed(model)
    modelled = anaerobic_course(model, params, t)
    rms = np.sqrt(np.nanmean((modelled - obs) ** 2, axis=0))
    return tuple(float(r / s) for r, s in zip(rms, SIGMA, strict=True))


def calibration_check(model, free):
    """Fit ``free`` to the anaerobic data with ``aquakin.calibrate``; the
    result and its RMS ratios."""
    t, obs, output = _observed(model)
    reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(1, T=293.15))
    result = aquakin.calibrate(
        reactor, anaerobic_start(model), jnp.asarray(obs), jnp.asarray(t), list(free),
        observation_fn=output, priors=None, loss="nll", sigma=jnp.asarray(SIGMA),
        laplace=aquakin.LaplaceConfig(method="gauss_newton"),
        optimizer=aquakin.OptimizerConfig(bounds={k: BOUNDS[k] for k in free}, n_starts=4),
    )
    return result, rms_ratios(model, result.params)


def test_calibration_check_qpha_in_range_reaches_the_acetate_uptake(asm3_biop):
    """A calibration check, not a validation: qPHA alone, inside its published
    range and off its bounds, brings the filtered-COD misfit within 1.5 times
    the authors' scatter (the criterion of the asm3 cases). The phosphate
    misfit it leaves (1.65 times) is the module docstring's finding, recorded
    in ``CALIBRATED`` and not asserted."""
    result, ratios = calibration_check(asm3_biop, ["qPHA"])
    assert "qPHA" not in result.at_bound
    assert ratios[1] <= 1.5, ratios
    assert_recorded(result, CALIBRATED[("qPHA",)])
