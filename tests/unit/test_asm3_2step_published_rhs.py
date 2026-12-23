"""``asm3_2step`` computes Kaelin et al. (2009)'s two-step ASM3 as published:
every process rate, stoichiometric coefficient and dC/dt of
``tests/published/asm3_2step.py``, transcribed from the paper before reading
the model file (#1739).
"""


import pytest

import aquakin
from tests.helpers import default_param
from tests.published import asm3_2step as published
from tests.published_rhs import Correspondence, compare, planted_failures

ASM3_2STEP = Correspondence(
    species={
        "S_O": "SO2", "S_S": "SS", "S_I": "SI", "S_NH": "SNH4", "S_NO2": "SNO2",
        "S_NO3": "SNO3", "S_N2": "SN2", "S_ALK": "SALK", "X_I": "XI", "X_S": "XS",
        "X_H": "XH", "X_STO": "XSTO", "X_AOB": "XAOB", "X_NOB": "XNOB", "X_TSS": "XSS",
    },
    processes={
        "hydrolysis": "Hydrolysis",
        "aerobic_storage": "Aerobic_storage_of_SS",
        "anoxic_storage_NO3": "Anoxic_storage_of_SS_NO3_NO2",
        "anoxic_storage_NO2": "Anoxic_storage_of_SS_NO2_N2",
        "aerobic_growth_H": "Aerobic_growth_of_XH",
        "anoxic_growth_H_NO3": "Anoxic_growth_of_XH_NO3_NO2",
        "anoxic_growth_H_NO2": "Anoxic_growth_of_XH_NO2_N2",
        "aerobic_endogenous_H": "Aerobic_endogenous_respiration_of_XH",
        "anoxic_endogenous_H_NO3": "Anoxic_endogenous_respiration_of_XH_NO3_NO2",
        "anoxic_endogenous_H_NO2": "Anoxic_endogenous_respiration_of_XH_NO2_N2",
        "aerobic_respiration_STO": "Aerobic_respiration_of_XSTO",
        "anoxic_respiration_STO_NO3": "Anoxic_respiration_of_XSTO_NO3_NO2",
        "anoxic_respiration_STO_NO2": "Anoxic_respiration_of_XSTO_NO2_N2",
        "growth_AOB": "Aerobic_growth_of_XAOB_nitritation",
        "aerobic_endogenous_AOB": "Aerobic_endogenous_respiration_of_XAOB",
        "anoxic_endogenous_AOB": "Anoxic_endogenous_respiration_of_XAOB",
        "growth_NOB": "Aerobic_growth_of_XNOB_nitratation",
        "aerobic_endogenous_NOB": "Aerobic_endogenous_respiration_of_XNOB",
        "anoxic_endogenous_NOB": "Anoxic_endogenous_respiration_of_XNOB",
    },
    scale={"S_ALK": 1e-3},
    differences={
        "S_ALK in kmol/m3": "the paper's alkalinity is in mol HCO3-/m3; the model's in kmol/m3",
        "temperature factors to six decimals": "the model writes each exp(theta) rounded "
        "to six decimals",
        "b_STO,O2 follows temperature": "Table 2 gives b_STO,O2 no temperature "
        "coefficient, but cites Koch et al. (2000) for it, whose Table 3 sets b_STO "
        "equal to b_H, which carries exp(0.07): the model follows that source, and the "
        "blank looks like an omission. At 10 degC the model's b_STO,O2 is exp(-0.7) = "
        "0.50 times the printed table's",
    },
    options={"theta_decimals": 6, "theta": {"b_STO_O2": 0.07}},
    parameters={
        "k_H": "kH", "k_STO": "kSTO", "mu_H": "muH", "b_H_O2": "bHO2", "b_STO_O2": "bSTOO2",
        "mu_AOB": "muAOB", "mu_NOB": "muNOB", "b_AOB": "bAOB", "b_NOB": "bNOB",
        "eta_H_NO3": "etaH_NO3", "eta_H_NO2": "etaH_NO2", "eta_H_end_NO3": "etaH_end_NO3",
        "eta_H_end_NO2": "etaH_end_NO2", "eta_N_end": "etaN_end", "K_X": "KX",
        "K_H_O2": "KHO2", "K_H_O2_inh": "KHO2inh", "K_H_SS": "KHSS", "K_H_NH4": "KHNH4",
        "K_H_NO3": "KHNO3", "K_H_NO2": "KHNO2", "K_H_ALK": "KHALK", "K_H_STO": "KHSTO",
        "K_AOB_O2": "KAOBO2", "K_NOB_O2": "KNOBO2", "K_AOB_NH4": "KAOBNH4",
        "K_NOB_NO2": "KNOBNO2", "K_N_ALK": "KNALK",
        "i_N_SI": "iN_SI", "i_N_SS": "iN_SS", "i_N_XI": "iN_XI", "i_N_XS": "iN_XS",
        "i_N_BM": "iN_BM", "i_TSS_XI": "iSS_XI", "i_TSS_XS": "iSS_XS",
        "i_TSS_STO": "iSS_STO", "i_TSS_BM": "iSS_BM", "f_SI": "fSI", "f_XI": "fXI",
        "Y_H_O2": "YHO2", "Y_H_NO3": "YHNO3", "Y_H_NO2": "YHNO2", "Y_STO_O2": "YSTOO2",
        "Y_STO_NO3": "YSTONO3", "Y_STO_NO2": "YSTONO2", "Y_AOB": "YAOB", "Y_NOB": "YNOB",
    },
)

#: States where the switches sit away from 0 and 1: oxygen near K_H,O2 =
#: 0.2, then near K_AOB,O2 = 0.8, then anoxic; ammonium at the heterotrophs'
#: 0.01 and the AOB's 0.14; nitrite at K_NOB,NO2 = 0.28.
STATES = [
    {"S_O": 0.3, "S_S": 12.0, "S_I": 30.0, "S_NH": 0.02, "S_NO2": 0.3, "S_NO3": 0.6,
     "S_N2": 5.0, "S_ALK": 0.2, "X_I": 400.0, "X_S": 900.0, "X_H": 1200.0, "X_STO": 150.0,
     "X_AOB": 60.0, "X_NOB": 20.0, "X_TSS": 2000.0},
    {"S_O": 1.0, "S_S": 5.0, "S_I": 30.0, "S_NH": 0.2, "S_NO2": 0.5, "S_NO3": 0.3,
     "S_N2": 5.0, "S_ALK": 0.7, "X_I": 400.0, "X_S": 1500.0, "X_H": 1000.0, "X_STO": 80.0,
     "X_AOB": 80.0, "X_NOB": 30.0, "X_TSS": 2200.0},
    {"S_O": 0.05, "S_S": 25.0, "S_I": 30.0, "S_NH": 0.008, "S_NO2": 0.15, "S_NO3": 1.0,
     "S_N2": 5.0, "S_ALK": 0.08, "X_I": 400.0, "X_S": 500.0, "X_H": 1400.0, "X_STO": 250.0,
     "X_AOB": 50.0, "X_NOB": 15.0, "X_TSS": 2100.0},
]


@pytest.fixture(scope="module")
def corr():
    """The correspondence with mu_NOB, which the paper selects differently in
    its two calibration periods, read from the model after checking it lies
    in Table 2's range."""
    mu_nob = default_param(aquakin.load_model("asm3_2step"), "muNOB")
    low, high = published.MU_NOB_RANGE
    assert low <= mu_nob <= high
    return Correspondence(
        **{**ASM3_2STEP.__dict__, "options": {**ASM3_2STEP.options, "mu_NOB": mu_nob}}
    )


@pytest.mark.parametrize("scaled", [False, True], ids=["defaults", "scaled"])
@pytest.mark.parametrize("T", [10.0, 15.0, 20.0])
@pytest.mark.parametrize("state", range(len(STATES)))
def test_asm3_2step_computes_the_published_rates_and_right_hand_side(corr, T, state, scaled):
    compare(aquakin.load_model("asm3_2step"), published, corr, STATES[state], T, scaled)


#: Errors planted in the model file that conserve mass: the comparison must
#: catch each, the paper's own p10(a) misprint among them.
PLANTED = {
    "swapped biomass": ("bNOB * M_SO2_H * [XNOB]", "bNOB * M_SO2_H * [XAOB]"),
    "the printed p10(a) ammonium constant": (
        'M_SNH4_AOB:     "monod([SNH4], KAOBNH4)"', 'M_SNH4_AOB:     "monod([SNH4], KHNH4)"'
    ),
    "reduction factor": ("bAOB * etaN_end * M_SNO3", "bAOB * etaH_end_NO3 * M_SNO3"),
}


@pytest.mark.parametrize("plant", sorted(PLANTED))
def test_the_comparison_fails_on_a_planted_error(tmp_path, corr, plant):
    """Each planted error fails the comparison somewhere."""
    old, new = PLANTED[plant]
    failures = planted_failures(
        "asm3_2step", old, new, tmp_path, published, corr, STATES, (10.0, 20.0)
    )
    assert failures > 0, f"the planted {plant} passed the comparison"
