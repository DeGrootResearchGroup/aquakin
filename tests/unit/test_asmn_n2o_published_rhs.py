"""``asmn_n2o``'s heterotroph, NOB, decay, ammonification and hydrolysis
processes are Hiatt & Grady (2008)'s ASMN: every rate, stoichiometric
coefficient and dC/dt of ``tests/published/asmn.py``, transcribed from the
paper before reading the model file (#1739), at 20 degC (the paper prints
its temperature functions' constants nowhere it holds).

PARTIAL: the model replaces ASMN's AOB growth (R9) by Pocquet et al.
(2016)'s five AOB processes with ASMN's free-ammonia and free-nitrous-acid
inhibitions added, a combination neither paper gives; those processes are
not compared here (``asm3_2step_n2o``'s test compares Pocquet's own), and
the ANRA sum takes the model's AOB growth in R9's place.
"""

import types

import numpy as np
import pytest

import aquakin
from tests.published import asmn
from tests.published_rhs import Correspondence, compare, model_state, planted_failures

MODEL = "asmn_n2o"

PROCESSES = {
    "R1": "R1_aerobic_growth_heterotrophs", "R2": "R2_anoxic_growth_heterotrophs_NO3_to_NO2",
    "R3": "R3_anoxic_growth_heterotrophs_NO2_to_NO",
    "R4": "R4_anoxic_growth_heterotrophs_NO_to_N2O",
    "R5": "R5_anoxic_growth_heterotrophs_N2O_to_N2", "R6": "R6_ANRA_NO3_to_NO2",
    "R7": "R7_ANRA_NO2_to_NH", "R8": "R8_decay_heterotrophs", "R10": "R10_growth_NOB",
    "R11": "R11_mixotrophic_growth_NOB", "R12": "R12_decay_AOB", "R13": "R13_decay_NOB",
    "R14": "R14_ammonification", "R15": "R15_hydrolysis_organics",
    "R16": "R16_hydrolysis_organic_n",
}
AOB = ("AOB_1_NH3_oxidation_to_NH2OH", "AOB_2_NH2OH_oxidation_to_NO_growth",
       "AOB_3_NO_oxidation_to_NO2", "AOB_4_N2O_production_NN_pathway",
       "AOB_5_N2O_production_ND_pathway")

SPECIES = {"X_S": "XS", "X_BH": "XB_H", "X_BA1": "XB_AOB", "X_BA2": "XB_NOB", "X_D": "XP",
           "S_S": "SS", "S_O": "SO", "S_NO3": "SNO3", "S_NO2": "SNO2", "S_NO": "SNO",
           "S_N2O": "SN2O", "S_NH": "SNH", "S_NS": "SND", "X_NS": "XND", "S_ALK": "SALK"}

PH = 7.5

CORR = Correspondence(
    species=SPECIES, processes=PROCESSES,
    differences={
        "exact nitrogen": "16/14, 8/14 and 48/14 for the printed 1.143, 0.571 and 3.43",
        "kelvin": "273.15 + T for eqs. (2) and (5)'s 273 + T",
        "free nitrous acid": "the exact HNO2 fraction S_NO2 / (1 + K_A 10^pH) for "
        "Anthonisen's S_NO2 / (K_A 10^pH) (1e-4 apart at pH 7.5)",
        "ANRA demand floored": "the nitrogen demand is floored at zero (the identity at "
        "these states)",
        "AOB": "Pocquet's AOB processes in R9's place, their growth in the ANRA sum",
        "N2": "R5's nitrogen gas is a species of the model; ASMN does not track it",
    },
    options={"kelvin": 273.15, "fna_fraction": True, "anra_floor": True, "pH": PH},
    conditions={"pH": PH},
    parameters={
        "mu_H": "muH", "b_LH": "bH", "Y_H": "Y_H", "eta_Y": "eta_Y", "eta_g2": "eta_g2",
        "eta_g3": "eta_g3", "eta_g4": "eta_g4", "eta_g5": "eta_g5", "K_S1": "KS1",
        "K_S2": "KS2", "K_S3": "KS3", "K_S4": "KS4", "K_S5": "KS5", "K_OH1": "KOH1",
        "K_OH2": "KOH2", "K_OH3": "KOH3", "K_OH4": "KOH4", "K_OH5": "KOH5", "K_NO3": "KNO3",
        "K_NO2": "KNO2", "K_NO": "KNO_H", "K_N2O": "KN2O", "K_I3NO": "KI3NO",
        "K_I4NO": "KI4NO", "K_I5NO": "KI5NO", "K_6NO3": "K6NO3", "K_I6NO2": "KI6NO2",
        "K_I6NH": "KI6NH", "K_7NO2": "K7NO2", "K_I7NH": "KI7NH", "mu_A2": "muNOB",
        "beta_g": "beta_g", "b_LA1": "bAOB", "b_LA2": "bNOB", "Y_A2": "Y_NOB",
        "K_FNA": "K_FNA", "K_S11": "KS11", "K_OA2": "KOA2", "K_I10FA": "KI10FA",
        "K_I10FNA": "KI10FNA", "f_D": "f_D", "i_NXB": "i_XB", "i_NXD": "i_XD",
        "eta_h": "eta_h", "k_a": "ka", "K_X": "KX", "K_N1": "KN1", "k_h": "kh",
    },
    extra=AOB,
)


def _reference():
    """ASMN without R9, the model's own AOB growth in its place in ANRA."""
    model = aquakin.load_model(MODEL)
    keep = [j for j, p in enumerate(asmn.PROCESSES) if p != "R9"]

    def rates(c, T_celsius, **options):
        C = model_state(model, asmn, CORR, c)
        cond = {"T": np.asarray([T_celsius + 273.15]), "pH": np.asarray([PH])}
        r = np.asarray(model.rates(C, model.default_parameters(), cond, 0))
        growth = float(r[model.reaction_names.index(AOB[1])])
        return asmn.rates(c, T_celsius, aob_growth=growth, **options)[keep]

    def stoichiometry(**options):
        # The named "exact nitrogen" difference.
        return asmn.stoichiometry(exact_nitrogen=True, **options)[keep]

    return types.SimpleNamespace(SPECIES=asmn.SPECIES, PROCESSES=tuple(
        p for p in asmn.PROCESSES if p != "R9"), rates=rates, stoichiometry=stoichiometry)


STATES = [
    {"X_S": 300.0, "X_BH": 1500.0, "X_BA1": 80.0, "X_BA2": 40.0, "X_D": 400.0, "S_S": 25.0,
     "S_O": 0.15, "S_NO3": 0.3, "S_NO2": 0.25, "S_NO": 0.04, "S_N2O": 0.06, "S_NH": 0.08,
     "S_NS": 1.0, "X_NS": 15.0, "S_ALK": 4.0},
    {"X_S": 150.0, "X_BH": 1200.0, "X_BA1": 100.0, "X_BA2": 60.0, "X_D": 400.0, "S_S": 40.0,
     "S_O": 0.05, "S_NO3": 0.15, "S_NO2": 0.1, "S_NO": 0.2, "S_N2O": 0.03, "S_NH": 0.03,
     "S_NS": 2.0, "X_NS": 8.0, "S_ALK": 4.0},
]


@pytest.mark.parametrize("scaled", [False, True], ids=["defaults", "scaled"])
@pytest.mark.parametrize("state", range(len(STATES)))
def test_asmn_processes_are_hiatt_and_gradys(state, scaled):
    compare(aquakin.load_model(MODEL), _reference(), CORR, STATES[state], 20.0, scaled)


#: Errors planted in the model file: each must fail the comparison.
PLANTED = {
    "printed ANRA reading": (
        'N_demand: "max(i_XB * (R1 + R2 + R3 + R4 + R5 + R_HAO_growth + R10 + R11) - R14, 0.0)"',
        'N_demand: "max(i_XB * (R1 + R2 + R3 + R4 + R5 + R_HAO_growth + R10 + R11 - R14), 0.0)"',
    ),
    "R3's nitric oxide inhibition dropped": (
        "* KOH3 / (KOH3 + [SO]) * KI3NO / (KI3NO + [SNO])", "* KOH3 / (KOH3 + [SO])"),
}


@pytest.mark.parametrize("plant", sorted(PLANTED))
def test_the_comparison_fails_on_a_planted_error(tmp_path, plant):
    old, new = PLANTED[plant]
    failures = planted_failures(MODEL, old, new, tmp_path, _reference(), CORR, STATES, (20.0,))
    assert failures > 0, f"the planted {plant} passed the comparison"
