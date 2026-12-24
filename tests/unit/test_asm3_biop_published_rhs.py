"""``asm3_biop`` computes ASM3 with the EAWAG Bio-P module as published:
every process rate, stoichiometric coefficient and dC/dt of
``tests/published/asm3_biop.py``, a transcription of Rieger et al. (2001) with
Hauduc et al. (2010)'s corrections, written from the paper before reading the
model file (#1739).
"""

import pytest

import aquakin
from tests.helpers import default_param
from tests.published import asm3_biop as published
from tests.published_rhs import Correspondence, compare, idle_processes, planted_failures

ASM3_BIOP = Correspondence(
    species={
        "S_O": "SO", "S_S": "SS", "S_I": "SI", "S_NH": "SNH4", "S_NO": "SNO", "S_N2": "SN2",
        "S_PO4": "SPO4", "S_HCO": "SHCO", "X_I": "XI", "X_S": "XS", "X_H": "XH",
        "X_STO": "XSTO", "X_PAO": "XPAO", "X_PP": "XPP", "X_PHA": "XPHA", "X_A": "XA",
        "X_TSS": "XTSS",
    },
    processes={
        "hydrolysis": "Hydrolysis",
        "aerobic_storage_STO": "Aerobic_storage_of_XSTO",
        "anoxic_storage_STO": "Anoxic_storage_of_XSTO",
        "aerobic_growth_H": "Aerobic_growth_of_XH",
        "anoxic_growth_H": "Anoxic_growth_of_XH_denitrification",
        "aerobic_endogenous_H": "Aerobic_endogenous_respiration_of_XH",
        "anoxic_endogenous_H": "Anoxic_endogenous_respiration_of_XH",
        "aerobic_respiration_STO": "Aerobic_respiration_of_XSTO",
        "anoxic_respiration_STO": "Anoxic_respiration_of_XSTO",
        "growth_A": "Growth_of_autotrophic_nitrifying_organisms",
        "aerobic_endogenous_A": "Aerobic_endogenous_respiration_of_XAUT",
        "anoxic_endogenous_A": "Anoxic_endogenous_respiration_of_XAUT",
        "storage_PHA": "Storage_of_XPHA",
        "aerobic_storage_PP": "Aerobic_storage_of_XPP",
        "anoxic_storage_PP": "Anoxic_storage_of_XPP",
        "aerobic_growth_PAO": "Aerobic_growth_of_XPAO",
        "anoxic_growth_PAO": "Anoxic_growth_of_XPAO",
        "aerobic_endogenous_PAO": "Aerobic_endogenous_respiration_of_XPAO",
        "anoxic_endogenous_PAO": "Anoxic_endogenous_respiration_of_XPAO",
        "aerobic_lysis_PP": "Aerobic_lysis_of_XPP",
        "anoxic_lysis_PP": "Anoxic_lysis_of_XPP",
        "aerobic_respiration_PHA": "Aerobic_respiration_of_XPHA",
        "anoxic_respiration_PHA": "Anoxic_respiration_of_XPHA",
    },
    scale={"S_HCO": 1e-3},
    differences={
        "S_HCO in kmol/m3": "the paper's bicarbonate is in mol/m3; the model's in kmol/m3",
        "temperature factors to six decimals": "the model writes each exp(theta_T) as a "
        "number rounded to six decimals (kH's 1.040811 for exp(0.04))",
    },
    options={"theta_decimals": 6},
    parameters={
        "k_H": "kH", "k_STO": "kSTO", "mu_H": "muH", "b_H": "bH", "b_STO": "bSto", "b_A": "bA",
        "q_PHA": "qPHA", "q_PP": "qPP", "mu_PAO": "muPAO", "b_PAO": "bPAO", "b_PP": "bPP",
        "b_PHA": "bPHA", "mu_A": "muA", "K_X": "KX", "eta_NO_H": "etaNO_H", "K_O_H": "KO_H",
        "K_NO_H": "KNO_H", "K_SS_H": "KSS_H", "K_STO": "KSTO_H", "K_NH_H": "KNH_H",
        "K_PO4_H": "KPO4_H", "K_HCO_H": "KHCO_H", "eta_NO_end_H": "etaNO_end_H",
        "K_NH_A": "KNH_A", "K_O_A": "KO_A", "K_HCO_A": "KHCO_A", "K_PO4_A": "KPO4_A",
        "eta_NO_end_A": "etaNO_end_A", "eta_NO_PAO": "etaNO_PAO",
        "eta_NO_end_PAO": "etaNO_end_PAO", "eta_NO_lys_PP": "etaNO_lys_PP",
        "eta_NO_resp_PHA": "etaNO_resp_PHA", "K_SS_PAO": "KSS_PAO", "K_HCO_PAO": "KHCO_PAO",
        "K_PP_PAO": "KPP_PAO", "K_O_PAO": "KO_PAO", "K_PHA": "KPHA", "K_max_PAO": "Kmax_PAO",
        "K_iPP_PAO": "KiPP_PAO", "K_NO_PAO": "KNO_PAO", "K_PO4_PP": "KPO4_PP",
        "K_PO4_PAO": "KPO4_PAO", "K_NH_PAO": "KNH_PAO",
        "f_XI": "fXI", "f_SI": "fSI", "Y_STO_O2": "YSTO_O2", "Y_STO_NO": "YSTO_NO",
        "Y_H_O2": "YH_O2", "Y_H_NO": "YH_NO", "Y_A": "YAUT", "Y_PAO_O2": "YPAO_O2",
        "Y_PAO_NO": "YPAO_NO", "Y_PHA": "YPHA", "Y_PO4": "YPO4", "i_N_SI": "iN_SI",
        "i_N_SS": "iN_SS", "i_N_XI": "iN_XI", "i_N_XS": "iN_XS", "i_N_BM": "iN_BM",
        "i_P_SS": "iP_SS", "i_P_SI": "iP_SI", "i_P_XI": "iP_XI", "i_P_XS": "iP_XS",
        "i_P_BM": "iP_BM", "i_TSS_XI": "iTSS_XI", "i_TSS_XS": "iTSS_XS",
        "i_TSS_STO": "iTSS_XSTO", "i_TSS_BM": "iTSS_BM", "i_TSS_PP": "iTSS_XPP",
    },
)

#: States (the paper's names and units) where the switches sit away from 0
#: and 1: oxygen near K_O,H = K_O,PAO = 0.2, then near K_O,A = 0.5 and anoxic;
#: X_PP / X_PAO below K_max,PAO = 0.2 so poly-P storage runs forwards.
STATES = [
    {"S_O": 0.3, "S_S": 12.0, "S_I": 30.0, "S_NH": 0.02, "S_NO": 0.4, "S_N2": 5.0,
     "S_PO4": 0.03, "S_HCO": 0.2, "X_I": 1500.0, "X_S": 900.0, "X_H": 1500.0,
     "X_STO": 120.0, "X_PAO": 900.0, "X_PP": 60.0, "X_PHA": 70.0, "X_A": 150.0,
     "X_TSS": 4000.0},
    {"S_O": 0.6, "S_S": 6.0, "S_I": 30.0, "S_NH": 1.2, "S_NO": 0.8, "S_N2": 5.0,
     "S_PO4": 0.15, "S_HCO": 0.6, "X_I": 1500.0, "X_S": 1600.0, "X_H": 1200.0,
     "X_STO": 200.0, "X_PAO": 1000.0, "X_PP": 120.0, "X_PHA": 150.0, "X_A": 120.0,
     "X_TSS": 4200.0},
    {"S_O": 0.05, "S_S": 20.0, "S_I": 30.0, "S_NH": 0.08, "S_NO": 0.3, "S_N2": 5.0,
     "S_PO4": 0.4, "S_HCO": 0.08, "X_I": 1500.0, "X_S": 500.0, "X_H": 1800.0,
     "X_STO": 90.0, "X_PAO": 800.0, "X_PP": 30.0, "X_PHA": 40.0, "X_A": 160.0,
     "X_TSS": 3900.0},
]


@pytest.fixture(scope="module")
def corr():
    """The correspondence with mu_A, which the paper gives as a range, read
    from the model once the test has checked it lies in that range."""
    mu_a = default_param(aquakin.load_model("asm3_biop"), "muA")
    low, high = published.MU_A_RANGE
    assert low <= mu_a <= high
    return Correspondence(
        **{**ASM3_BIOP.__dict__, "options": {**ASM3_BIOP.options, "mu_A": mu_a}}
    )


@pytest.mark.verifies(
    "asm3_biop",
    source="Rieger et al. 2001, Tables 3, 4, 7 and 8",
    against="published_equations",
    scope="full",
)
@pytest.mark.parametrize("scaled", [False, True], ids=["defaults", "scaled"])
@pytest.mark.parametrize("T", [10.0, 15.0, 20.0])
@pytest.mark.parametrize("state", range(len(STATES)))
def test_asm3_biop_computes_the_published_rates_and_right_hand_side(corr, T, state, scaled):
    compare(aquakin.load_model("asm3_biop"), published, corr, STATES[state], T, scaled)


#: Errors planted in the model file that conserve mass: the comparison must
#: catch each.
PLANTED = {
    "swapped biomass": ('rate: "bPAO * Monod_SO_PAO * [XPAO]"', 'rate: "bPAO * Monod_SO_PAO * [XH]"'),
    "an uncorrected Hauduc erratum (b_H for b_STO)": (
        'rate: "bSto * Monod_SO * [XSTO]"', 'rate: "bH * Monod_SO * [XSTO]"'
    ),
    "wrong half-saturation": ("KPHA: {value: 0.1,", "KPHA: {value: 0.11,"),
}


@pytest.mark.parametrize("plant", sorted(PLANTED))
def test_the_comparison_fails_on_a_planted_error(tmp_path, corr, plant):
    """Each planted error fails the comparison somewhere."""
    old, new = PLANTED[plant]
    failures = planted_failures(
        "asm3_biop", old, new, tmp_path, published, corr, STATES, (10.0, 20.0)
    )
    assert failures > 0, f"the planted {plant} passed the comparison"


def test_every_process_runs_in_some_state(corr):
    """A process with a zero rate in every state is compared only as 0 = 0."""
    assert not idle_processes(published, corr, STATES)
