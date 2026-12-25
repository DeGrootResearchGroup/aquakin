"""Validation: the shipped ``wats_sewer`` sulfur processes against published data.

Three cases, one per sulfur process:

A. **Sulfide formation in a force main** (Nielsen et al. 2008, Fig. 5, p. 21):
   19 area-specific formation rates, normalized by the authors to 20 degC,
   against the readily available substrate ``S_S + X_S,fast``. The authors'
   rate law (Eq. 1, p. 20) is the model's ``sulfate_reduction_biofilm``. Its
   constant is set by the wastewater class, 0.001-0.002 (domestic),
   0.003-0.006 (mixed domestic and foodstuff industry) and 0.007-0.010 g^0.5
   m^-0.5 h^-1 (mainly foodstuff industry) (p. 20); the authors placed this
   catchment in the mixed class (p. 18), so the case runs the model at the
   class centre, 0.0045 h^-1. The shipped 0.0015 h^-1 is the domestic centre.

B. **Chemical oxidation in sterilized wastewater** (Nielsen et al. 2006,
   Fig. 2a, p. 278): Aalborg East wastewater, autoclaved, pH 8 and 20 degC,
   sulfide dosed once and DO dosed twice. Nielsen et al. (2004, Table 4,
   p. 191) give low-rate and high-rate constant sets (half and twice the
   average the model ships) chosen so that more than 90 % of their measured
   rates fall between them (p. 190); the case asserts the measured sulfide
   lies between runs with those two sets.

C. **Oxidation by a sewer biofilm** (Nielsen et al. 2005, Fig. 3, p. 4123):
   a biofilm reactor at A/V = 140 m^-1, 20 degC and pH 7.6. In the first
   aeration cycle the biofilm's oxygen uptake is heterotrophic only; the
   authors set their half-order heterotrophic constant from it (Eq. 2,
   p. 4121), and the case does the same for the model's ``k_12_o2``. Sulfide
   (5.5 g S/m3) is added with the second aeration; the case asserts the
   measured sulfide lies between runs at ``k_sox_f`` x 0.6 and x 1.4, the
   spread of the replicate rate constants (Fig. 4, p. 4124).

The heterotrophic carbon processes are not validated here: the data that
would test them (Vollertsen & Hvitved-Jacobsen 1999, Tanaka et al. 2000) are
not held.

Every value is read from the published figure (600 dpi render; marker
centres located to about 3 px, stated per figure below).

References
----------
Nielsen, A.H., Vollertsen, J. & Hvitved-Jacobsen, T. (2004). Chemical sulfide
oxidation of wastewater - effects of pH and temperature. Water Sci. Technol.
50(4), 185-192.
Nielsen, A.H., Hvitved-Jacobsen, T. & Vollertsen, J. (2005). Kinetics and
stoichiometry of sulfide oxidation by sewer biofilms. Water Res. 39, 4119-4125.
Nielsen, A.H., Vollertsen, J. & Hvitved-Jacobsen, T. (2006). Kinetics and
stoichiometry of aerobic sulfide oxidation in wastewater from sewers - effects
of pH and temperature. Water Environ. Res. 78(3), 275-283.
Nielsen, A.H., Vollertsen, J., Jensen, H.S., Madsen, H.I. &
Hvitved-Jacobsen, T. (2008). Aerobic and anaerobic transformations of sulfide
in a sewer system - field study and model simulations. Water Environ. Res.
80(1), 16-25.
"""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq

import aquakin
from tests.helpers import published_values

pytestmark = pytest.mark.validation

# Nielsen et al. (2008), Fig. 5: (S_S + X_S,fast g COD/m3, rate mg S m-2 h-1),
# read to +/- 0.2 g/m3 and +/- 0.3 mg S m-2 h-1.
FORMATION_RATES = [
    (49.5, 26.3), (59.1, 23.4), (66.2, 55.7), (76.0, 39.1), (77.5, 54.2),
    (77.8, 45.9), (86.1, 14.4), (89.1, 41.3), (95.6, 66.8), (95.6, 69.7),
    (98.2, 70.7), (100.0, 52.6), (102.3, 51.1), (104.6, 79.3), (106.3, 71.7),
    (111.2, 19.6), (113.9, 52.1), (155.4, 67.6), (168.0, 115.3),
]  # fmt: skip
# The class constants of p. 20, g^0.5 m^-0.5 h^-1.
MIXED_CLASS = (0.003, 0.006)
ALL_CLASSES = (0.001, 0.010)

# Nielsen et al. (2006), Fig. 2a: (time h, sulfide g S/m3), read to
# +/- 0.01 h and +/- 0.03 g S/m3. DO is 4.15 g/m3 at the first sample and is
# dosed back to 5.07 g/m3 at 1.97 h, just before the 2.02 h sample, read off the
# continuous DO trace.
STERILE_SULFIDE = [
    (0.07, 9.40), (0.20, 8.94), (0.43, 8.22), (0.77, 7.53), (1.00, 7.17),
    (1.26, 6.73), (1.88, 5.95), (2.02, 5.55), (2.65, 4.56), (3.42, 3.82),
    (3.65, 3.57), (4.18, 3.14), (5.00, 2.53), (6.00, 1.95),
]  # fmt: skip
STERILE_DO = (4.15, 5.07)
REDOSE_H = 1.97
# Nielsen et al. (2004), Table 4: the low-rate and high-rate sets are the
# average (which the model ships as k_h2sc and k_hsc) halved and doubled: the
# sets ``nielsen_2004_low`` and ``nielsen_2004_high``.
LOW_RATE = published_values("wats_sewer", "nielsen_2004_low")
HIGH_RATE = published_values("wats_sewer", "nielsen_2004_high")

# Nielsen et al. (2005), Fig. 3. First aeration cycle, DO (time h, g O2/m3)
# read off the continuous trace to +/- 0.05 g O2/m3; second cycle, sulfide
# (time h, g S/m3) read to +/- 0.003 h and +/- 0.03 g S/m3, with DO aerated
# back to 5.3 g O2/m3 at the first sulfide sample.
BIOFILM_FIRST_CYCLE_DO = [(0.1, 3.83), (0.2, 2.78), (0.3, 1.90), (0.4, 1.26), (0.6, 0.40), (0.7, 0.19)]
BIOFILM_SULFIDE = [
    (0.951, 5.50), (0.967, 4.30), (0.983, 3.50), (1.000, 3.02), (1.040, 1.79),
    (1.067, 1.02), (1.101, 0.55), (1.133, 0.24), (1.164, 0.09), (1.264, 0.01),
]  # fmt: skip
BIOFILM_DO = 5.3
BIOFILM_A_V = 140.0  # m-1 (p. 4123)
BIOFILM_PH = 7.6  # in situ pH (p. 4122)
# Replicate spread of the biofilm rate constant (Fig. 4, p. 4124).
REPLICATE_SPREAD = (0.6, 1.4)
# Readily degradable substrate in the biofilm reactor: high enough that the
# heterotrophic uptake is zero order in it, as the paper's Eq. 2 assumes.
BIOFILM_S_B = 200.0
# Reading error of a sulfide point, g S/m3.
SULFIDE_READING = 0.03

HOURS_PER_DAY = 24.0


def _state(model, *, sulfide, oxygen, inorganic_carbon, readily_degradable=0.0):
    """A wastewater with no heterotrophic biomass or degradable substrate in the
    bulk, apart from ``readily_degradable`` (g COD/m3 of ``S_B``)."""
    return model.concentrations(
        S_B=readily_degradable,
        S_VFA=0.0,
        X_BH=0.0,
        X_S1=0.0,
        X_S2=0.0,
        S_NO=0.0,
        S_H2=0.0,
        sumS=sulfide,
        S_O=oxygen,
        S_CO2=inorganic_carbon,
    )


def _inorganic_carbon_for_ph(model, conditions, target_ph, **state):
    """The ``S_CO2`` that puts the model's charge-balance pH at ``target_ph``:
    the papers adjusted the pH with acid or base, which the model expresses
    through its inorganic carbon at a fixed cation charge."""
    arrays = {k: jnp.asarray([v]) for k, v in conditions.items()}
    params = model.default_parameters()

    def offset(s_co2):
        C = _state(model, inorganic_carbon=s_co2, **state)
        return float(model.derived_condition_fn(C, params, arrays, 0)["pH"]) - target_ph

    return brentq(offset, 20.0, 150.0)


def areal_formation_rate(model, a_h2s_per_hour, substrate):
    """The model's area-specific sulfide formation rate (mg S m-2 h-1) at each
    readily degradable substrate in ``substrate`` (g COD/m3), with ``a_h2s``
    set to ``a_h2s_per_hour`` (g^0.5 m^-0.5 h^-1) and every other parameter at
    its shipped value. Anaerobic, no nitrate, 20 degC, A/V = 1, the substrate
    given as S_B."""
    params = model.parameter_values({"a_h2s": a_h2s_per_hour * HOURS_PER_DAY})
    arrays = {"T": jnp.asarray([20.0]), "A_V": jnp.asarray([1.0]), "X_BF": jnp.asarray([0.0])}
    reaction = model.reaction_names.index("sulfate_reduction_biofilm")

    def areal_rate(s):  # mg S m-2 h-1
        C = _state(model, sulfide=0.0, oxygen=0.0, inorganic_carbon=20.0, readily_degradable=s)
        return float(model.rates(C, params, arrays, 0)[reaction]) * 1e3 / HOURS_PER_DAY

    return np.array([areal_rate(s) for s in substrate])


def formation_ratios(model, a_h2s_per_hour):
    """Measured/modelled area-specific sulfide formation rate at each point of
    Nielsen et al. (2008), Fig. 5, with ``a_h2s`` set to ``a_h2s_per_hour``
    (g^0.5 m^-0.5 h^-1) and every other parameter at its shipped value
    (``areal_formation_rate``)."""
    substrate, measured = np.array(FORMATION_RATES).T
    return measured / areal_formation_rate(model, a_h2s_per_hour, substrate)


@pytest.mark.validates(
    "wats_sewer",
    source="Nielsen et al. 2008, Fig. 5",
    against="source_data",
    parameters="published",
)
def test_sulfide_formation_rate_law_matches_nielsen_2008_field_rates(wats_sewer):
    """With the mixed-class constant, the geometric mean of measured/modelled
    rate lies inside the mixed class (0.67-1.33 of its centre), and every
    measured rate lies between the model's rates at the lowest and highest
    class constants. (The model gives a geometric mean of 1.10; the points
    span 0.34-1.98 of the model. With the shipped domestic-class a_h2s,
    0.0015 h-1, the geometric mean is 3.31: the shipped default predicts a
    third of this catchment's formation rate.)"""
    centre = 0.5 * sum(MIXED_CLASS)
    substrate = np.array(FORMATION_RATES)[:, 0]
    ratio = formation_ratios(wats_sewer, centre)
    geometric_mean = float(np.exp(np.log(ratio).mean()))
    low, high = (k / centre for k in MIXED_CLASS)
    assert low <= geometric_mean <= high, f"geometric mean measured/modelled {geometric_mean:.2f}"
    lowest, highest = (k / centre for k in ALL_CLASSES)
    outside = [
        (float(s), round(float(r), 2)) for s, r in zip(substrate, ratio, strict=True) if not lowest <= r <= highest
    ]
    assert outside == [], f"(substrate, measured/modelled) outside the published classes: {outside}"


def sterile_run(model, rates):
    """Fig. 2a with the chemical constants ``rates`` (the shipped ones when
    empty) and the biological oxidation off (the wastewater is sterilized).
    Each DO pulse is solved from its own first measured sulfide and its dosed DO, so a run that
    ran out of oxygen in the first pulse does not carry the sulfide it could not
    oxidize into the second. Returns sulfide and DO at the sampling times."""
    conditions = {"T": 20.0, "A_V": 0.0, "X_BF": 0.0}
    params = model.parameter_values({**rates, "k_sII_b_pHopt": 0.0})
    reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(**conditions))
    data = np.array(STERILE_SULFIDE)
    sulfide, oxygen = [], []
    for pulse, dosed in zip((data[:, 0] <= REDOSE_H, data[:, 0] > REDOSE_H), STERILE_DO, strict=True):
        times, measured = data[pulse].T
        state = {"sulfide": measured[0], "oxygen": dosed}
        s_co2 = _inorganic_carbon_for_ph(model, conditions, 8.0, **state)
        sol = reactor.solve(
            _state(model, inorganic_carbon=s_co2, **state),
            params=params,
            t_span=(times[0] / HOURS_PER_DAY, times[-1] / HOURS_PER_DAY),
            t_eval=jnp.asarray(times / HOURS_PER_DAY),
        )
        C = np.asarray(sol.C).reshape(len(times), -1)
        sulfide.append(C[:, model.species_index["sumS"]])
        oxygen.append(C[:, model.species_index["S_O"]])
    return np.concatenate(sulfide), np.concatenate(oxygen)


@pytest.mark.validates(
    "wats_sewer",
    source="Nielsen et al. 2004",
    against="source_data",
    parameters="shipped",
)
def test_chemical_oxidation_lies_between_the_nielsen_2004_rate_sets(wats_sewer):
    model = wats_sewer
    """Two checks of the measured run against the low-rate and high-rate sets.

    1. Every measured sulfide point lies between the two runs (plus the reading
       error) wherever the high-rate run still has oxygen. Once its oxygen is
       gone its sulfide is held by the reaction coefficient, not by the
       kinetics the sets bracket.
    2. The first DO pulse ran out between 1.88 h (sulfide still falling, DO
       about zero) and the second dose at 1.97 h. The high-rate run must have
       run out by then, and the low-rate run must still hold oxygen.

    The measured points lie between the low-rate and average runs. With the
    shipped defaults (the average set) the first pulse's oxygen runs out at
    about 1.2 h against 1.9 h measured, and the sulfide is 6.51 against 7.17
    g S/m3 measured at 1.00 h and 1.49 against 1.95 at 6.00 h."""
    data = np.array(STERILE_SULFIDE)
    times, measured = data.T
    low, low_oxygen = sterile_run(model, LOW_RATE)
    high, high_oxygen = sterile_run(model, HIGH_RATE)
    kinetic = high_oxygen > 0.05
    assert kinetic.sum() >= 4, "too few points with oxygen in the high-rate run"
    slower = kinetic & (measured > low + SULFIDE_READING)
    faster = kinetic & (measured < high - SULFIDE_READING)
    assert not slower.any(), f"slower than the low-rate set at t = {times[slower]} h"
    assert not faster.any(), f"faster than the high-rate set at t = {times[faster]} h"
    exhausted = times == 1.88
    assert high_oxygen[exhausted] < 0.05, "the high-rate run still holds oxygen at 1.88 h"
    assert low_oxygen[exhausted] > 0.05, "the low-rate run ran out of oxygen before 1.88 h"


def biofilm_k_12_o2(model):
    """``k_12_o2`` (d-1 units of the model) from the first aeration cycle of
    Nielsen et al. (2005), Fig. 3, as the paper set its heterotrophic constant
    (Eq. 2): under half-order uptake sqrt(DO) falls linearly in time at half
    the bulk constant, which is k_12_o2 times A/V and the substrate saturation
    of the model's biofilm growth rate."""
    t, do = np.array(BIOFILM_FIRST_CYCLE_DO).T
    slope = -np.polyfit(t, np.sqrt(do), 1)[0] * HOURS_PER_DAY
    saturation = BIOFILM_S_B / (float(model.parameter_values()[model.param_index["k_sf"]]) + BIOFILM_S_B)
    return 2.0 * slope / (BIOFILM_A_V * saturation)


def biofilm_sulfide(model, *, k_sox_f_scale=1.0, k_12_o2=None):
    """Sulfide at the sampling times of the second aeration cycle of Nielsen et
    al. (2005), Fig. 3, with ``k_sox_f`` scaled from its shipped value and
    ``k_12_o2`` as given (the shipped value when ``None``)."""
    conditions = {"T": 20.0, "A_V": BIOFILM_A_V, "X_BF": 10.0}
    t0, s0 = BIOFILM_SULFIDE[0]
    state = {"sulfide": s0, "oxygen": BIOFILM_DO, "readily_degradable": BIOFILM_S_B}
    s_co2 = _inorganic_carbon_for_ph(model, conditions, BIOFILM_PH, **state)
    shipped = model.parameter_values()
    overrides = {"k_sox_f": float(shipped[model.param_index["k_sox_f"]]) * k_sox_f_scale}
    if k_12_o2 is not None:
        overrides["k_12_o2"] = k_12_o2
    times = np.array([t for t, _ in BIOFILM_SULFIDE])
    reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(**conditions))
    sol = reactor.solve(
        _state(model, inorganic_carbon=s_co2, **state),
        params=model.parameter_values(overrides),
        t_span=(t0 / HOURS_PER_DAY, times[-1] / HOURS_PER_DAY),
        t_eval=jnp.asarray(times / HOURS_PER_DAY),
    )
    return np.asarray(sol.C).reshape(len(times), -1)[:, model.species_index["sumS"]]


@pytest.mark.validates(
    "wats_sewer",
    source="Nielsen et al. 2005",
    against="source_data",
    parameters="published",
)
def test_biofilm_oxidation_lies_within_the_nielsen_2005_replicate_spread(wats_sewer):
    """With ``k_12_o2`` set from the first aeration cycle, every measured
    sulfide point of the second cycle lies between the runs at ``k_sox_f``
    x 0.6 and x 1.4 (plus the reading error). (The cycle gives k_12_o2 = 0.89
    against the shipped 4.0, below the 2-6 range of its prior: this
    reactor's pre-aerated wastewater held little degradable substrate. With the shipped defaults the heterotrophs take the oxygen
    first and the sulfide stalls at 2.1-2.6 g S/m3 from 1.07 h, against
    1.02-0.01 measured.)"""
    times, measured = np.array(BIOFILM_SULFIDE).T
    k_12_o2 = biofilm_k_12_o2(wats_sewer)
    slow, fast = (biofilm_sulfide(wats_sewer, k_sox_f_scale=s, k_12_o2=k_12_o2) for s in REPLICATE_SPREAD)
    outside = (measured > slow + SULFIDE_READING) | (measured < fast - SULFIDE_READING)
    assert not outside.any(), f"outside the replicate spread at t = {times[outside]} h"
