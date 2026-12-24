"""``asmn_n2o`` computes the ASMN model with a two-pathway AOB as published:
every process rate, stoichiometric coefficient and dC/dt of
``tests/published/asmn_n2o.py``, a transcription of Hiatt & Grady (2008) and
Pocquet et al. (2016) written from the papers before reading the model file
(#1739).
"""

import math

import pytest

import aquakin
from tests.published import asmn_n2o as published
from tests.published_rhs import (
    Correspondence,
    compare,
    idle_processes,
    planted_failures,
)

ASMN_N2O = Correspondence(
    species={
        "X_S": "XS", "X_BH": "XB_H", "X_BA1": "XB_AOB", "X_BA2": "XB_NOB", "X_D": "XP",
        "S_S": "SS", "S_O": "SO", "S_NO3": "SNO3", "S_NO2": "SNO2", "S_NO": "SNO",
        "S_N2O": "SN2O", "S_N2": "SN2", "S_NH": "SNH", "S_NS": "SND", "X_NS": "XND",
        "S_ALK": "SALK", "S_NH2OH": "SNH2OH",
    },
    processes=dict(zip(published.PROCESSES, (
        "R1_aerobic_growth_heterotrophs", "R2_anoxic_growth_heterotrophs_NO3_to_NO2",
        "R3_anoxic_growth_heterotrophs_NO2_to_NO", "R4_anoxic_growth_heterotrophs_NO_to_N2O",
        "R5_anoxic_growth_heterotrophs_N2O_to_N2", "R6_ANRA_NO3_to_NO2", "R7_ANRA_NO2_to_NH",
        "R8_decay_heterotrophs", "AOB_1_NH3_oxidation_to_NH2OH",
        "AOB_2_NH2OH_oxidation_to_NO_growth", "AOB_3_NO_oxidation_to_NO2",
        "AOB_4_N2O_production_NN_pathway", "AOB_5_N2O_production_ND_pathway", "R10_growth_NOB",
        "R11_mixotrophic_growth_NOB", "R12_decay_AOB", "R13_decay_NOB", "R14_ammonification",
        "R15_hydrolysis_organics", "R16_hydrolysis_organic_n",
    ), strict=True)),
    differences={
        "ammonia oxidation": "the first AOB process has the switches and constants of ASMN's R9 "
        "(free ammonia with substrate inhibition, inhibition by free nitrous acid) where "
        "Pocquet has Monod switches with K_NH3 = 0.20 and K_O2 = 1.0",
        "one biomass nitrogen content": "AOB take ASMN's 0.086 g N/g COD, as the other biomass "
        "does and the lysis processes release, where Pocquet has 0.07",
        "ammonification in nitrogen": "R6 and R7 follow i_N/XB times the growth, less R14, "
        "where Eqs 12 and 13 print i_N/XB times both",
        "ammonia-limited growth": "the heterotrophs' maximum rate has the ammonia switch of "
        "Eq. 19, which Table 3 leaves out",
        "exact electron factors": "16/14, 8/14 and 48/14 where Table 4 prints 1.143, 0.571 "
        "and 3.43",
        "acid and nitrite sum to total nitrite": "S_NO2 / (1 + K_A 10^pH), where Anthonisen's "
        "Eq. 4 leaves out the 1 (0.03 % at pH 7)",
        "zero Celsius": "273.15 K in the two equilibria, where Eqs 3 and 5 print 273",
        "AOB temperature factor": "theta is e^0.094 rounded to six decimals",
        "nitrogen demand not negative": "the model floors the demand that drives R6 and R7 at "
        "zero; it is positive at these states",
    },
    options={
        "asmn_ammonia_oxidation": True, "shared": {"i_NBM": "i_NXB"},
        "ammonification_in_nitrogen": True, "ammonia_limited_growth": True, "plus_one": True,
        "zero_celsius": 273.15, "theta": math.log(1.098560),
    },
    stoich_options={"shared": {"i_NBM": "i_NXB"}, "exact_nitrogen": True},
    parameters={
        "mu_H": "muH", "b_LH": "bH", "Y_H": "Y_H", "eta_Y": "eta_Y", "eta_g2": "eta_g2",
        "eta_g3": "eta_g3", "eta_g4": "eta_g4", "eta_g5": "eta_g5", "K_S1": "KS1", "K_S2": "KS2",
        "K_S3": "KS3", "K_S4": "KS4", "K_S5": "KS5", "K_OH1": "KOH1", "K_OH2": "KOH2",
        "K_OH3": "KOH3", "K_OH4": "KOH4", "K_OH5": "KOH5", "K_NO3": "KNO3", "K_NO2": "KNO2",
        "K_NO": "KNO_H", "K_N2O": "KN2O", "K_I3NO": "KI3NO", "K_I4NO": "KI4NO",
        "K_I5NO": "KI5NO", "K_N1": "KN1", "K_6NO3": "K6NO3", "K_I6NO2": "KI6NO2",
        "K_I6NH": "KI6NH", "K_7NO2": "K7NO2", "K_I7NH": "KI7NH", "f_ANRA": "f_ANRA",
        "mu_A2": "muNOB", "b_LA2": "bNOB", "Y_A2": "Y_NOB", "beta_g": "beta_g", "K_S11": "KS11",
        "K_OA2": "KOA2", "K_FNA": "K_FNA", "K_I10FNA": "KI10FNA", "K_I10FA": "KI10FA",
        "b_LA1": "bAOB", "f_D": "f_D", "i_NXB": "i_XB", "i_NXD": "i_XD", "eta_h": "eta_h",
        "k_h": "kh", "K_X": "KX", "k_a": "ka",
        "mu_AOB": "muAOB", "Y_AOB": "Y_AOB", "eta_ND": "eta_ND", "eta_NN": "eta_NN",
        "K_FA": "K_NH3_AOB", "K_I9FA": "KI9FA", "K_I9FNA": "KI9FNA", "K_OA1": "K_O2_AOB_1",
        "K_NH2OH": "K_NH2OH_AOB", "K_HNO2": "K_HNO2_AOB", "K_NO_HAO": "K_NO_AOB_HAO",
        "K_NO_NN": "K_NO_AOB_NN", "K_I_O2": "KI_O2_AOB", "K_O2_ND": "K_O2_AOB_ND",
        "K_O2_2": "K_O2_AOB_2",
    },
)

_BIOMASS = {"X_S": 90.0, "X_BH": 800.0, "X_BA1": 60.0, "X_BA2": 40.0, "X_D": 200.0, "S_N2": 3.0,
            "X_NS": 6.0, "S_ALK": 5.0}
#: States where the switches sit away from 0 and 1: near-neutral with scarce
#: ammonia (assimilative reduction runs), alkaline with free ammonia near its
#: inhibition constants, and acid with free nitrous acid near its own.
STATES = [
    {**_BIOMASS, "S_S": 25.0, "S_O": 0.15, "S_NO3": 0.2, "S_NO2": 0.1, "S_NO": 0.1, "S_N2O": 0.06,
     "S_NH": 0.06, "S_NS": 0.02, "S_NH2OH": 0.5},
    {**_BIOMASS, "S_S": 12.0, "S_O": 0.7, "S_NO3": 0.4, "S_NO2": 6.0, "S_NO": 0.004, "S_N2O": 0.03,
     "S_NH": 9.0, "S_NS": 0.05, "S_NH2OH": 1.2},
    {**_BIOMASS, "S_S": 45.0, "S_O": 0.08, "S_NO3": 0.1, "S_NO2": 30.0, "S_NO": 0.3, "S_N2O": 0.1,
     "S_NH": 25.0, "S_NS": 0.01, "S_NH2OH": 0.2},
]
CONDITIONS = [{"pH": 7.2}, {"pH": 8.4}, {"pH": 6.1}]


def test_free_nitrous_acid_is_read_as_fig_2_needs():
    """Fig. 2's NOB growth curve peaks near 190 mg N/L of nitrite at pH 7.6 and
    32 degC, so free nitrous acid lies there between the constants it is
    compared with. Eq. 4 read as a product puts it there; the printed sum
    1 / (K_A + 10^pH), with K_A below 1, is under a tenth of the lower one."""
    peak = published.free_nitrous_acid(190.0, 7.6, 32.0)
    k = published.HIATT_GRADY
    assert k["K_FNA"] < peak < k["K_I10FNA"]
    assert 0.1 * k["K_FNA"] > 190.0 / 10**7.6


def test_table_4s_alkalinity_is_the_charge_of_the_two_pathway_steps():
    """Ammonium oxidized to nitrite through processes 1-3 takes up Table 4's
    1/(7 Y) of alkalinity per growth, plus the assimilated ammonium's."""
    k = published.constants()
    M = published.stoichiometry()
    alk = published.SPECIES.index("S_ALK")
    aob = [M[published.PROCESSES.index(f"AOB{n}"), alk] for n in (1, 2, 3)]
    Y = k["Y_AOB"]
    assert (aob[0] + aob[2]) / Y + aob[1] == pytest.approx(-k["i_NBM"] / 14 - 1 / (7 * Y))


@pytest.mark.parametrize("state", range(len(STATES)))
@pytest.mark.parametrize("T", [10.0, 15.0, 20.0])
def test_the_nitrogen_demand_is_positive_at_the_states(state, T):
    """The model floors the demand that R6 and R7 follow at zero, so the
    comparison checks them only where they run."""
    r = published.rates(STATES[state], T, **ASMN_N2O.options, **CONDITIONS[state])
    assert r[published.PROCESSES.index("R7")] > 0


def test_every_process_runs_at_some_state():
    assert idle_processes(published, ASMN_N2O, STATES, conditions=CONDITIONS) == []


@pytest.mark.verifies(
    "asmn_n2o",
    source="Hiatt & Grady 2008 and Pocquet et al. 2016",
    against="published_equations",
    scope="full",
)
@pytest.mark.parametrize("scaled", [False, True], ids=["defaults", "scaled"])
@pytest.mark.parametrize("T", [10.0, 15.0, 20.0])
@pytest.mark.parametrize("state", range(len(STATES)))
def test_asmn_n2o_computes_the_published_rates_and_right_hand_side(T, state, scaled):
    compare(aquakin.load_model("asmn_n2o"), published, ASMN_N2O, STATES[state], T, scaled,
            CONDITIONS[state])


#: Errors planted in the model file that conserve mass.
PLANTED = {
    "nitrous oxide growth on nitric oxide's oxygen constant": (
        "KOH5 / (KOH5 + [SO]) * KI5NO", "KOH4 / (KOH4 + [SO]) * KI5NO"
    ),
    "mixotrophic growth on the heterotrophs' constant": (
        "[SS] / (KS11 + [SS])", "[SS] / (KS1 + [SS])"
    ),
    "nitrite in place of its acid in the ND pathway": (
        "S_FNA / (S_FNA + K_HNO2_AOB)", "[SNO2] / ([SNO2] + K_HNO2_AOB)"
    ),
    "swapped decay": ('rate: "bAOB * [XB_AOB]"', 'rate: "bNOB * [XB_AOB]"'),
    "ammonification left out of the demand": ("R10 + R11) - R14, 0.0)", "R10 + R11), 0.0)"),
}


@pytest.mark.parametrize("plant", sorted(PLANTED))
def test_the_comparison_fails_on_a_planted_error(tmp_path, plant):
    old, new = PLANTED[plant]
    failures = planted_failures(
        "asmn_n2o", old, new, tmp_path, published, ASMN_N2O, STATES, (10.0, 20.0), CONDITIONS
    )
    assert failures > 0, f"the planted {plant} passed the comparison"
