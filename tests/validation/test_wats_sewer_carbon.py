"""The shipped ``wats_sewer`` heterotrophic carbon processes against published
data (#1630).

Every case runs the model with no biofilm unless it says otherwise, at
20 degC, with no nitrate or sulfide, so only the heterotrophic processes act.
The oxygen uptake rate (OUR) is ``-dS_O/dt`` from the model's own reaction
term. The dissolved oxygen is held far above ``k_o`` (500 g O2/m3; the
experiments kept 1-9 g/m3), so it never limits, as in a respirometer. Each
case says whether it is a **validation** (the data are independent of the
shipped constants) or a **calibration check** (the constants, or the parameter
set the case runs, were derived from the same data).

A. **Acetate spikes, a calibration check** (Hvitved-Jacobsen, Vollertsen &
   Nielsen 2013, Fig. 10.9 and Table 10.2, pp. 330-333; the data of Vollertsen
   & Hvitved-Jacobsen 1999). Six OUR runs on one wastewater; at 70-74 h, once
   the wastewater's own substrate is spent, 20-70 g COD/m3 of acetate is added.
   Table 10.2 gives the yield, growth rate, saturation constant and
   maintenance rate the authors computed from each run (Eqs 10.1-10.3), so
   the case asserts the model with each run's own set, as the owner's
   convention asks for a published parameter set. The active biomass at the
   dose, the one value not published, is fitted to the measured rising branch
   (the book: OUR is proportional to the biomass under non-limited growth,
   Eq. 10.5). The oxygen taken up above the pre-dose rate from the dose to the
   peak (when the acetate runs out), summed over the six runs, must then be
   within ``OXYGEN_TOL`` of the measured sum: it measures the yield, which
   sets the oxygen per gram of acetate. The modelled peak times are recorded
   (``TABLE_10_2_PEAK_TIMES``), not asserted: the 30 g run peaks 0.7 h early
   even with its own set, as the book's own simulation of it does.

   **The shipped defaults are recorded, not asserted** (``SHIPPED_SPIKES``):
   with ``y_hw`` 0.55 against the runs' 0.65-0.71 they take up 1.24 times the
   measured oxygen (1.03-1.40 per run), about 4.4 standard errors of the
   per-run ratios above 1. The shipped 0.55 is within the book's own range
   (Table 9.6: 0.50-0.60; p. 184, "typically about 0.55") and is Dronninglund's
   calibrated value (Table 10.3); this wastewater's yield lies above that
   range. A default change is the owner's decision.

B. **Biofilm oxygen uptake, a validation of the rate law's form** (Bjerre et
   al. 1998b in the book, Table 5.2 and Fig. 5.7, pp. 186-187; Emscher sewer
   biofilms with the organic substrate non-limiting). The authors fitted
   ``r_O = k S_O^n`` per station, with ``n`` 0.35-0.53. The model's biofilm
   uptake (Eq. 5.3) is half order in the bulk DO; the case asserts that its
   order lies inside the measured range. **The magnitude is recorded, not
   asserted** (``BIOFILM_RATIO_AT_20C``): at saturating substrate the shipped
   ``k_12_o2`` (4 /d, Calabro et al. 2009) takes up 1.3-2.4 times the measured
   rates at 20 degC. The book gives no temperature for these experiments; the
   model (``a_f`` = 1.05) would agree only at 2-15 degC. Bjerre et al. (1998b)
   is not held, so this stays open.

C. **Anaerobic periods, a validation** (the book's Example 10.3 and
   Fig. 10.14, pp. 343-345; Tanaka & Hvitved-Jacobsen 1998). In a parallel
   aerobic/anaerobic OUR run, the OUR immediately before and after a 5 h
   anaerobic period is the same, about 16 g O2/m3/h: the heterotrophs keep
   their aerobic activity through anaerobic conditions (confirmed to 24 h,
   p. 345). The model has no anaerobic decay of ``X_BH``, so with substrate in
   excess it must resume at the rate it left. (The book's anaerobic matrix,
   Table 9.3, carries a decay of X_Hw, Eq. 6.23, with no value given and "only
   if the biomass is exposed to long-term anaerobic conditions", p. 250; the
   shipped model omits it, which these data support up to 24 h.) The net readily degradable COD
   the period produced (6.4 g COD/m3 in 5 h, 1.3 g COD/m3/h) is recorded, not
   asserted: the run's hydrolysable COD and biomass are not given. With the
   shipped ``eta_an`` the model reaches it at ``X_S1/X_BH`` = 1.5, a plausible
   ratio.

D. **Raw-wastewater OUR curves, a calibration check of the initial state**
   (Nielsen & Vollertsen 2021, Fig. 2, p. 4): three runs on Frejlev
   wastewater at 20 +/- 2 degC in a sealed flask, the first 17-23 h, before
   any sulfide is added, being heterotrophic only (p. 4). The COD fractions
   are not reported, so they and the initial biomass are fitted per run with
   the shipped kinetics. The biomass the curves imply must lie within two
   standard deviations of the authors' own determination (17.3 +/- 9.5
   g COD/m3, p. 9), and does (8, 9 and 33). **The shape is not reached, a
   finding** (``NIELSEN_2021_SHIPPED``): the RMS misfit is about a fifth of
   each peak, ten times each curve's own scatter. The measured OUR rises
   almost linearly for 5-8 h where the model grows exponentially and stops
   abruptly, overshooting the peaks by about a quarter; Table 10.2's kinetics
   do no better. The authors fitted their own kinetic set (p. 8), not
   published.

E. **OUR curves with their COD fractions, a calibration check** (the book's
   Fig. 3.11, p. 99, 20 degC). The fractions printed on the figure "are the
   result of model simulation of the measured OUR curves" (p. 99), with WATS
   kinetics the book does not give. With them and the shipped kinetics the
   peak of (a) is 18 % low and its late plateau 50 % high
   (``FIG_3_11_RECORDED``); its peak comes 0.2 h late, three times the reading
   (recorded). Curve (b)'s late plateau, slow hydrolysis balancing
   maintenance, is reached (asserted). ``aquakin.calibrate`` fits the growth
   rate and the two hydrolysis rates, chosen from the misfit and bounded by the
   book's Table 9.6 (growth) and Calabro et al. (2009), Table 1 (hydrolysis):
   they come off their bounds (asserted), but the misfit stays 5-6 times the
   reading; the four hydrolysis constants together do no better.
   **A finding**: with the printed fractions, the shipped formulation does not
   reproduce these curves with up to four in-range constants. It is not an
   implementation difference: the shipped aerobic processes are the book's
   Table 9.1 and the Table 10.1 the authors simulated with, term by term
   (growth on S_F + S_A with one K_Sw, maintenance from S_S and then
   endogenously from X_Hw, hydrolysis on X_Sn/X_Hw, per day, alpha_w), and
   agree with the book's equations rate by rate to round-off (the script on
   #1739). Their
   kinetics are not given, so whether they lie outside the published ranges
   cannot be told.

Not covered: **anoxic heterotrophic growth**. No held paper measures it with
the COD known; the book's Fig. 5.16 (NUR against OUR) gives no conditions.
Vollertsen & Hvitved-Jacobsen (1999) and Tanaka et al. (2000) are on the
literature repository's Wanted list.

Every value is read from the published figure rendered at 300-400 dpi; the
reading error is stated with each data set. About 4 minutes in all.

References
----------
Hvitved-Jacobsen, T., Vollertsen, J. & Nielsen, A.H. (2013). Sewer Processes:
Microbial and Chemical Process Engineering of Sewer Networks, 2nd ed. CRC
Press.
Nielsen, A.H. & Vollertsen, J. (2021). Model parameters for aerobic
biological sulfide oxidation in sewer wastewater. Water 13(7), 981.
Calabro, P.S., Mannina, G. & Viviani, G. (2009). In sewer processes:
mathematical model development and sensitivity analysis. Water Sci. Technol.
60(1), 107-115.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import least_squares, minimize_scalar

import aquakin
from tests.validation.fit_uncertainty import assert_recorded

pytestmark = pytest.mark.validation

HOURS_PER_DAY = 24.0
#: A respirometer's DO, far above k_o (0.05 g/m3), so it never limits.
NON_LIMITING_DO = 500.0
#: A flask: no biofilm.
FLASK = {"T": 20.0, "A_V": 0.0, "X_BF": 0.0}


def respirometer(model, params, conditions=FLASK):
    """A batch reactor under ``conditions`` and its OUR (g O2/m3/h) as a
    function of a stack of states."""
    arrays = {k: jnp.asarray([v]) for k, v in conditions.items()}
    oxygen = model.species_index["S_O"]
    our = jax.jit(jax.vmap(lambda C: -model.dCdt(C, params, arrays, 0)[oxygen] / HOURS_PER_DAY))
    return aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(**conditions)), our


def our_series(reactor, our, start, params, hours):
    """The OUR (g O2/m3/h) of a respirometer run from ``start`` at ``hours``."""
    sol = reactor.solve(start, params=params, t_span=(0.0, hours[-1] / HOURS_PER_DAY),
                        t_eval=jnp.asarray(hours / HOURS_PER_DAY))
    return np.asarray(our(jnp.asarray(np.asarray(sol.C).reshape(len(hours), -1))))


def wastewater(model, **amounts):
    """A sample with the given COD fractions (g COD/m3), no nitrate or sulfide,
    and the DO non-limiting."""
    base = {"S_B": 0.0, "S_VFA": 0.0, "X_BH": 0.0, "X_S1": 0.0, "X_S2": 0.0, "S_NO": 0.0, "S_H2": 0.0, "sumS": 0.0}
    return model.concentrations(**{**base, "S_O": NON_LIMITING_DO, **amounts})


# --- A. Acetate spikes (book Fig. 10.9, Table 10.2) ---------------------------


class Spike(NamedTuple):
    """One run of Fig. 10.9 around its acetate dose, read from the solid
    (measured) curve: the dose time (h), the OUR just before and just after
    it, and the rising branch and its peak, as (h after the dose, OUR)."""

    t0: float
    base: float
    jump: float
    peak: tuple
    rise: list


#: Fig. 10.9 (p. 330), rendered at 300 dpi (5.2 px/h, 33 px per g O2/m3/h),
#: read to about +/- 0.2 h and +/- 0.05 g O2/m3/h. The measured curve joins
#: samples by straight lines, so its peak is the last sample before the drop.
SPIKES = {
    20: Spike(t0=70.10, base=1.16, jump=2.31, peak=(2.61, 4.08),
              rise=[(0.39, 2.42), (0.68, 2.72), (0.97, 3.06), (1.45, 3.43), (1.83, 3.82)]),
    30: Spike(t0=72.80, base=0.92, jump=2.43, peak=(3.77, 5.46),
              rise=[(0.39, 2.51), (0.77, 2.81), (1.16, 3.12), (1.74, 3.43), (1.93, 3.73),
                    (2.32, 4.04), (2.7, 4.34), (2.9, 4.65), (3.28, 4.95)]),
    40: Spike(t0=71.26, base=0.76, jump=2.34, peak=(4.15, 5.06),
              rise=[(0.29, 2.42), (0.58, 2.72), (1.16, 3.12), (1.74, 3.43), (2.12, 3.73),
                    (2.41, 4.1), (2.7, 4.4), (3.96, 4.71)]),
    50: Spike(t0=73.57, base=0.73, jump=3.17, peak=(4.15, 7.39),
              rise=[(0.29, 3.24), (0.58, 3.55), (0.87, 3.85), (1.16, 4.16), (1.35, 4.46),
                    (1.74, 4.77), (1.93, 5.08), (2.32, 5.38), (2.51, 5.69), (2.9, 5.99),
                    (3.09, 6.3), (3.48, 6.61), (3.96, 6.91)]),
    60: Spike(t0=71.83, base=0.86, jump=2.68, peak=(4.63, 6.71),
              rise=[(0.1, 3.09), (1.16, 3.39), (1.54, 3.7), (1.64, 4.16), (2.03, 4.56),
                    (2.7, 4.86), (3.09, 5.17), (3.28, 5.47), (3.67, 5.78), (4.25, 6.09), (4.44, 6.39)]),
    70: Spike(t0=73.77, base=1.02, jump=2.49, peak=(5.31, 8.09),
              rise=[(0.39, 2.57), (0.68, 2.87), (0.97, 3.18), (1.35, 3.49), (1.54, 3.79),
                    (1.93, 4.1), (2.32, 4.4), (2.51, 4.71), (2.8, 5.02), (3.09, 5.32),
                    (3.28, 5.63), (3.57, 5.93), (3.86, 6.24), (4.06, 6.54), (4.25, 6.85),
                    (4.63, 7.16), (5.12, 7.46), (5.21, 7.77)]),
}  # fmt: skip

#: Table 10.2 (p. 333): each run's yield, growth rate (/d), saturation
#: constant (g COD/m3) and maintenance rate (/d), as the model's parameters.
TABLE_10_2 = {
    20: {"y_hw": 0.65, "mu_h": 5.4, "k_sw": 0.7, "q_m": 2.13},
    30: {"y_hw": 0.66, "mu_h": 5.6, "k_sw": 0.9, "q_m": 1.02},
    40: {"y_hw": 0.71, "mu_h": 4.7, "k_sw": 0.9, "q_m": 1.02},
    50: {"y_hw": 0.67, "mu_h": 5.7, "k_sw": 1.0, "q_m": 1.15},
    60: {"y_hw": 0.67, "mu_h": 5.3, "k_sw": 1.1, "q_m": 0.87},
    70: {"y_hw": 0.65, "mu_h": 5.3, "k_sw": 0.8, "q_m": 1.02},
}

#: The summed spike oxygen: the per-run modelled/measured ratios scatter by
#: 0.13 (one standard deviation, Table 10.2's sets), so the mean of six is
#: known to about 0.055; 0.15 is between two and three of those.
OXYGEN_TOL = 0.15
#: Table 10.2's sets: the summed ratio (0.93) and, per dose, the modelled and
#: measured peak times (h after the dose), recorded, not asserted.
TABLE_10_2_PEAK_TIMES = {20: (2.52, 2.61), 30: (3.03, 3.77), 40: (3.72, 4.15),
                         50: (3.71, 4.15), 60: (4.59, 4.63), 70: (5.34, 5.31)}

#: The shipped defaults on the same runs (recorded, not asserted): the summed
#: oxygen ratio and the per-run range.
SHIPPED_SPIKES = {"oxygen_ratio": 1.24, "per_run": (1.03, 1.40)}


def measured_spike_oxygen(spike):
    """The oxygen (g O2/m3) taken up above the pre-dose OUR from the dose to
    the peak, integrating the read curve (the jump is vertical at the dose)."""
    t = np.array([0.0] + [p[0] for p in spike.rise] + [spike.peak[0]])
    our = np.array([spike.jump] + [p[1] for p in spike.rise] + [spike.peak[1]])
    return float(np.trapezoid(our - spike.base, t))


def spike_run(model, params, dose, spike):
    """The model's run after the dose, from the biomass (one fitted value)
    whose OUR best matches the measured rising branch: the hours, the OUR
    there, the model's own pre-dose rate and the fitted biomass."""
    reactor, our = respirometer(model, params)
    hours = np.linspace(0.0, spike.peak[0] + 2.0, 401)

    def run(biomass):
        return our_series(reactor, our, wastewater(model, S_VFA=dose, X_BH=biomass), params, hours)

    t_rise = np.array([0.0] + [p[0] for p in spike.rise])
    rise = np.array([spike.jump] + [p[1] for p in spike.rise])
    fit = minimize_scalar(
        lambda log_biomass: float(np.sum((np.interp(t_rise, hours, run(np.exp(log_biomass))) - rise) ** 2)),
        bounds=(np.log(2.0), np.log(80.0)), method="bounded", options={"xatol": 1e-3},
    )
    biomass = float(np.exp(fit.x))
    before = float(our(wastewater(model, X_BH=biomass)[None])[0])
    return hours, run(biomass), before, biomass


def modelled_spike(model, params, dose, spike):
    """The model's run after the dose (:func:`spike_run`): the peak time (h),
    and the oxygen (g O2/m3) above the model's own pre-dose rate from the dose
    to its peak."""
    hours, rate, before, _ = spike_run(model, params, dose, spike)
    k = int(np.argmax(rate))
    return float(hours[k]), float(np.trapezoid(rate[: k + 1] - before, hours[: k + 1]))


def test_calibration_check_table_10_2_sets_reproduce_the_acetate_spikes(wats_sewer):
    """A calibration check: with each run's own Table 10.2 set, the oxygen
    taken up above the pre-dose rate from the dose to the peak, summed over
    the six runs, is within ``OXYGEN_TOL`` of the measured sum."""
    modelled = measured = 0.0
    for dose, spike in SPIKES.items():
        _, oxygen = modelled_spike(wats_sewer, wats_sewer.parameter_values(TABLE_10_2[dose]), dose, spike)
        modelled += oxygen
        measured += measured_spike_oxygen(spike)
    assert modelled / measured == pytest.approx(1.0, abs=OXYGEN_TOL)


#: The yields the read curves imply against Table 10.2's: per run they differ
#: by -0.04 to +0.08 (the authors subtract a rising maintenance line, this
#: reading the flat pre-dose rate), a standard deviation of 0.045, so their
#: means are known to about 0.02; 0.04 is two of those.
YIELD_MEAN_TOL = 0.04


def test_the_read_spikes_imply_table_10_2_s_mean_yield():
    """The digitized curves, read the authors' way (Eq. 10.1, the oxygen above
    the pre-dose rate standing for the growth oxygen), give a mean yield within
    ``YIELD_MEAN_TOL`` of Table 10.2's mean: the reading is good enough to
    test the model's yield on."""
    implied = [1.0 - measured_spike_oxygen(spike) / dose for dose, spike in SPIKES.items()]
    published = [TABLE_10_2[dose]["y_hw"] for dose in SPIKES]
    assert np.mean(implied) == pytest.approx(np.mean(published), abs=YIELD_MEAN_TOL)


# --- B. Biofilm oxygen uptake (Bjerre et al. 1998b, book Table 5.2) ------------

#: Table 5.2 (p. 186): per station, the fitted r_O = k S_O^n (g O2/m2/h) and
#: the DO range (g O2/m3) it was fitted over, substrate non-limiting.
BJERRE_STATIONS = {
    "St. 52": (0.07, 0.46, (0.0, 1.5)),
    "St. 36": (0.11, 0.53, (0.2, 5.5)),
    "St. 23": (0.08, 0.45, (0.2, 8.0)),
    "St. 10": (0.10, 0.35, (0.2, 6.5)),
}
#: Saturating readily degradable substrate for the biofilm (k_sf is 5).
BIOFILM_SUBSTRATE = 2000.0

#: The shipped model's rate over Bjerre's at 20 degC, per station across its DO
#: range (recorded, not asserted).
BIOFILM_RATIO_AT_20C = {"St. 52": (2.22, 2.41), "St. 36": (1.44, 1.58), "St. 23": (1.91, 2.31), "St. 10": (1.30, 2.20)}


def biofilm_flux(model, oxygen):
    """The biofilm's oxygen uptake per m2 (g O2/m2/h) at bulk DO ``oxygen``,
    substrate saturating, no suspended biomass, 20 degC."""
    conditions = {"T": 20.0, "A_V": 1.0, "X_BF": 10.0}
    arrays = {k: jnp.asarray([v]) for k, v in conditions.items()}
    C = wastewater(model, S_B=BIOFILM_SUBSTRATE).at[model.species_index["S_O"]].set(oxygen)
    rate = model.dCdt(C, model.parameter_values(), arrays, 0)[model.species_index["S_O"]]
    return -float(rate) / HOURS_PER_DAY


@pytest.mark.validates(
    "wats_sewer",
    source="Bjerre et al. 1998b, as Hvitved-Jacobsen, Vollertsen & Nielsen 2013, Table 5.2 and Fig. 5.7, give it",
    against="independent_data",
    parameters="shipped",
)
def test_biofilm_uptake_order_in_oxygen_lies_in_bjerre_s_range(wats_sewer):
    """A validation of the form: the model's biofilm uptake order in the bulk
    DO (the slope of log rate on log DO between 0.5 and 6 g O2/m3) lies inside
    the orders the four stations were fitted with (0.35-0.53)."""
    low, high = 0.5, 6.0
    order = np.log(biofilm_flux(wats_sewer, high) / biofilm_flux(wats_sewer, low)) / np.log(high / low)
    orders = [n for _, n, _ in BJERRE_STATIONS.values()]
    assert min(orders) <= order <= max(orders), order


# --- C. Anaerobic periods (book Example 10.3, Fig. 10.14) ----------------------

#: Fig. 10.14 and p. 345: the OUR just before and just after the first, 5 h
#: anaerobic period, both "about 16" g O2/m3/h, read to +/- 1.
ANAEROBIC_HOURS = 5.0
OUR_BEFORE_AFTER = (16.0, 16.0)
OUR_READING = 1.0
#: The book's net readily degradable COD produced in that period (recorded).
ANAEROBIC_PRODUCTION = {"g_COD_per_m3": 6.4, "rate_per_h": 1.3, "shipped_X_S1_over_X_BH": 1.5}


def our_after_anaerobic_period(model, our_before=OUR_BEFORE_AFTER[0], hours=ANAEROBIC_HOURS):
    """The OUR (g O2/m3/h) on re-aeration of biomass that took up
    ``our_before`` with substrate in excess, after ``hours`` with no DO and
    no nitrate."""
    params = model.parameter_values()
    reactor, our = respirometer(model, params)
    plenty = {"S_B": 400.0, "X_S1": 100.0}
    biomass = our_before / float(our(wastewater(model, X_BH=1.0, **plenty)[None])[0])
    oxygen = model.species_index["S_O"]
    start = wastewater(model, X_BH=biomass, **plenty).at[oxygen].set(0.0)
    sol = reactor.solve(start, params=params, t_span=(0.0, hours / HOURS_PER_DAY),
                        t_eval=jnp.asarray([hours / HOURS_PER_DAY]))
    after = jnp.asarray(np.asarray(sol.C).reshape(1, -1)[0]).at[oxygen].set(NON_LIMITING_DO)
    return float(our(after[None])[0])


@pytest.mark.validates(
    "wats_sewer",
    source="Tanaka & Hvitved-Jacobsen 1998, as Hvitved-Jacobsen, Vollertsen & Nielsen 2013, Example 10.3 and Fig. 10.14, give it",
    against="independent_data",
    parameters="shipped",
)
def test_heterotrophs_resume_after_an_anaerobic_period_at_the_rate_they_left(wats_sewer):
    """A validation: biomass giving 16 g O2/m3/h with substrate in excess,
    held anaerobic for 5 h (no DO, no nitrate), resumes within the reading of
    the measured OUR after it, as Tanaka & Hvitved-Jacobsen measured."""
    assert our_after_anaerobic_period(wats_sewer) == pytest.approx(OUR_BEFORE_AFTER[1], abs=OUR_READING)


# --- D. Raw-wastewater OUR curves (Nielsen & Vollertsen 2021, Fig. 2) ----------

#: Fig. 2 (p. 4), rendered at 400 dpi, the heterotrophic part of each run
#: (before the first sulfide dose at 23, 23 and 17.5 h), sampled hourly:
#: (h, g O2/m3/h), read to +/- 0.02, 0.04 and 0.1 (one pixel per panel).
NIELSEN_2021 = [
    [(1.0, 2.49), (2.0, 3.12), (3.0, 3.91), (4.0, 4.27), (5.0, 4.94), (6.0, 5.23), (7.0, 4.86),
     (8.0, 4.84), (9.0, 4.66), (10.0, 4.41), (11.0, 4.02), (12.0, 3.93), (13.0, 3.86), (14.0, 3.56),
     (15.0, 3.45), (16.0, 3.16), (17.0, 3.05), (18.0, 2.77), (19.0, 2.68), (20.0, 2.52), (21.0, 2.42),
     (22.0, 2.36)],
    [(1.0, 3.06), (2.0, 4.24), (3.0, 4.88), (4.0, 5.9), (5.0, 7.09), (6.0, 8.14), (7.0, 9.17),
     (8.0, 9.53), (9.0, 7.75), (10.0, 7.39), (11.0, 6.53), (12.0, 4.97), (13.0, 4.51), (14.0, 4.11),
     (15.0, 3.93), (16.0, 3.56), (17.0, 3.32), (18.0, 3.11), (19.0, 3.02), (20.0, 2.84), (21.0, 3.02),
     (22.0, 2.82)],
    [(1.0, 10.89), (2.0, 14.65), (3.0, 20.69), (4.0, 23.19), (5.0, 21.04), (6.0, 21.45), (7.0, 20.83),
     (8.0, 15.52), (9.0, 11.43), (10.0, 8.93), (11.0, 7.57), (12.0, 6.72), (13.0, 6.02), (14.0, 5.42),
     (15.0, 4.87), (16.0, 4.27), (17.0, 4.3)],
]  # fmt: skip
#: The initial heterotrophic biomass the authors determined from the organic
#: matter transformations, mean and standard deviation (p. 9), g COD/m3.
NIELSEN_2021_BIOMASS = (17.33, 9.52)
#: Bounds of the fitted initial pools (g COD/m3): wide, so the biomass the
#: curves imply is not set by them.
POOL_BOUNDS = {"S_B": (1.0, 300.0), "X_S1": (1.0, 600.0), "X_S2": (1.0, 1200.0), "X_BH": (1.0, 100.0)}
#: With the shipped kinetics and the fitted pools (recorded, not asserted):
#: the fitted biomass, and the RMS misfit as a fraction of each run's peak.
#: Each curve's own short-term scatter is 0.07, 0.15 and 0.52 g O2/m3/h
#: (1-1.5 % of the peak), so the misfit is about ten times it.
NIELSEN_2021_SHIPPED = {"X_BH": (8.0, 9.3, 33.0), "rms_over_peak": (0.18, 0.21, 0.20)}


def fit_initial_pools(model, curve):
    """The initial S_B, X_S1, X_S2 and X_BH (g COD/m3) that best match one
    OUR curve with ``model``'s shipped kinetics (least squares, three
    starts), and the RMS misfit (g O2/m3/h)."""
    params = model.parameter_values()
    reactor, our = respirometer(model, params)
    t, measured = np.array(curve).T

    def misfit(log_pools):
        start = wastewater(model, **dict(zip(POOL_BOUNDS, np.exp(log_pools), strict=True)))
        return our_series(reactor, our, start, params, t) - measured

    low, high = (np.log([b[i] for b in POOL_BOUNDS.values()]) for i in (0, 1))
    starts = ([40.0, 100.0, 200.0, 17.33], [100.0, 200.0, 100.0, 30.0], [10.0, 50.0, 400.0, 8.0])
    best = min((least_squares(misfit, np.log(x0), bounds=(low, high)) for x0 in starts), key=lambda f: f.cost)
    return dict(zip(POOL_BOUNDS, np.exp(best.x), strict=True)), float(np.sqrt(np.mean(best.fun**2)))


def test_calibration_check_raw_wastewater_curves_imply_the_paper_s_biomass(wats_sewer):
    """A calibration check of the initial state: fitted to each of Nielsen &
    Vollertsen's three curves with the shipped kinetics, the initial
    heterotrophic biomass lies within two standard deviations of the
    authors' own determination (17.3 +/- 9.5 g COD/m3). The shape of the
    curves is not reached (``NIELSEN_2021_SHIPPED``, recorded): the measured
    OUR rises almost linearly for 5-8 h where the model grows exponentially
    and stops abruptly, overshooting the peaks by about a quarter, with
    Table 10.2's kinetics as with the shipped ones."""
    mean, std = NIELSEN_2021_BIOMASS
    for curve in NIELSEN_2021:
        pools, _ = fit_initial_pools(wats_sewer, curve)
        assert abs(pools["X_BH"] - mean) <= 2.0 * std, pools


# --- E. Book Fig. 3.11: OUR curves with their COD fractions --------------------

#: Fig. 3.11 (p. 99), rendered at 400 dpi, sampled hourly (h, g O2/m3/h), read
#: to +/- 2 px: 0.073 for (a), 0.018 for (b).
FIG_3_11 = {
    "a": [(1.0, 5.77), (2.0, 8.47), (3.0, 11.55), (4.0, 13.71), (5.0, 6.86), (6.0, 6.38), (7.0, 5.94),
          (8.0, 5.32), (9.0, 4.76), (10.0, 3.98), (11.0, 3.52), (12.0, 3.52), (13.0, 3.48), (14.0, 3.28),
          (15.0, 3.15), (16.0, 3.04), (17.0, 2.9), (18.0, 2.82), (19.0, 2.68), (20.0, 2.57), (21.0, 2.49),
          (22.0, 2.42)],
    "b": [(1.0, 0.848), (2.0, 0.944), (3.0, 0.953), (4.0, 0.939), (5.0, 0.907), (6.0, 0.871),
          (7.0, 0.834), (8.0, 0.793), (9.0, 0.751), (10.0, 0.71), (11.0, 0.664), (12.0, 0.614),
          (13.0, 0.586), (14.0, 0.582), (15.0, 0.582), (16.0, 0.568), (17.0, 0.55), (18.0, 0.522),
          (19.0, 0.49), (20.0, 0.486), (21.0, 0.495), (22.0, 0.504)],
}  # fmt: skip
FIG_3_11_READING = {"a": 0.073, "b": 0.018}
#: The COD fractions printed on the figure (g COD/m3; the second "X_S1" on
#: each panel is X_S2). S_S is given as the model's S_B.
FIG_3_11_FRACTIONS = {
    "a": {"X_BH": 16.0, "S_B": 50.0, "X_S1": 101.0, "X_S2": 285.0},
    "b": {"X_BH": 7.0, "S_B": 0.0, "X_S1": 13.0, "X_S2": 64.0},
}
#: The calibrated kinetics, chosen by the misfit (the peak height in (a), the
#: late plateau): growth within the book's Table 9.6 range, hydrolysis within
#: Calabro et al. (2009), Table 1.
FIG_3_11_BOUNDS = {"mu_h": (4.0, 8.0), "k_h1": (0.5, 12.0), "k_h2": (0.1, 12.0)}
#: Recorded, not asserted: the RMS misfit of (a) and (b) in units of their
#: reading, shipped and calibrated, and the calibrated values with their
#: standard deviations, widened by the misfit (``fit_uncertainty``) to 5.9 times what
#: the reading alone gives (shipped: 6.7, 5.0 and 0.5 /d).
FIG_3_11_RECORDED = {
    "shipped_rms": (18.1, 8.5),
    "calibrated_rms": (5.3, 6.0),
    "calibrated": {"mu_h": (7.29, 0.10), "k_h1": (10.6, 0.5), "k_h2": (0.138, 0.057)},
    # All four hydrolysis constants (k_h1, K_X1, k_h2, K_X2) fitted inside
    # Calabro's ranges instead: 10.3 and 6.3, with k_h2 and K_X2 on bounds.
    "hydrolysis_calibrated_rms": (10.3, 6.3),
    # The shipped model's peak of (a): 4.02 h against 3.80 measured (read to
    # +/- 0.07 h), 11.4 against 14.0 g O2/m3/h.
    "shipped_peak_a": ((4.02, 11.4), (3.80, 14.0)),
}
#: Curve (b)'s late plateau (12-22 h), where hydrolysis of the slow fraction
#: balances maintenance.
LATE_PLATEAU = (12.0, 22.0)


def fig_3_11_rms(model, params):
    """The RMS misfit of each curve at ``params``, in units of its reading."""
    reactor, our = respirometer(model, params)
    out = {}
    for name, curve in FIG_3_11.items():
        t, measured = np.array(curve).T
        modelled = our_series(reactor, our, wastewater(model, **FIG_3_11_FRACTIONS[name]), params, t)
        out[name] = float(np.sqrt(np.mean((modelled - measured) ** 2)) / FIG_3_11_READING[name])
    return out


def calibrate_fig_3_11(model):
    """``aquakin.calibrate`` of ``FIG_3_11_BOUNDS`` to both curves at once."""
    arrays = {k: jnp.asarray([v]) for k, v in FLASK.items()}
    oxygen = model.species_index["S_O"]
    reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(**FLASK))
    starts, observed, times, sigma = [], [], [], []
    for name, curve in FIG_3_11.items():
        t, measured = np.array(curve).T
        starts.append(wastewater(model, **FIG_3_11_FRACTIONS[name]))
        observed.append(jnp.asarray(measured)[:, None])
        times.append(jnp.asarray(t / HOURS_PER_DAY))
        sigma.append(jnp.asarray([FIG_3_11_READING[name]]))
    return aquakin.calibrate(
        reactor, starts, observed, times, list(FIG_3_11_BOUNDS),
        observation_fn=lambda C, p: jnp.atleast_1d(-model.dCdt(C, p, arrays, 0)[oxygen] / HOURS_PER_DAY),
        loss="nll", sigma=sigma, priors=None, laplace=aquakin.LaplaceConfig(method="gauss_newton"),
        optimizer=aquakin.OptimizerConfig(bounds=FIG_3_11_BOUNDS, n_starts=3),
    )


def test_calibration_check_fig_3_11_growth_and_hydrolysis_fit_inside_their_ranges(wats_sewer):
    """A calibration check: the fractions were fitted to these curves with
    WATS kinetics the book does not give. Growth and both hydrolysis rates,
    fitted inside their literature ranges, come off their bounds (a fit that
    needed a value outside its range would end on it). They do not reach the
    reading (``FIG_3_11_RECORDED``)."""
    result = calibrate_fig_3_11(wats_sewer)
    assert not result.at_bound, result.at_bound
    assert_recorded(result, FIG_3_11_RECORDED["calibrated"])


def late_plateau_offset(model, params, name="b"):
    """The mean of modelled minus measured OUR (g O2/m3/h) over
    ``LATE_PLATEAU`` for curve ``name`` of Fig. 3.11."""
    reactor, our = respirometer(model, params)
    t, measured = np.array(FIG_3_11[name]).T
    modelled = our_series(reactor, our, wastewater(model, **FIG_3_11_FRACTIONS[name]), params, t)
    late = (t >= LATE_PLATEAU[0]) & (t <= LATE_PLATEAU[1])
    return float(np.mean(modelled[late] - measured[late]))


def test_calibration_check_fig_3_11_b_s_late_plateau_is_the_shipped_model_s(wats_sewer):
    """A calibration check (the fractions were fitted to the curve): with the
    printed fractions and the shipped kinetics, curve (b)'s late plateau,
    slow hydrolysis balancing maintenance, is reached: the mean offset over
    12-22 h is within the reading. (The model's is 0.008 g O2/m3/h.)"""
    assert abs(late_plateau_offset(wats_sewer, wats_sewer.parameter_values())) <= FIG_3_11_READING["b"]
