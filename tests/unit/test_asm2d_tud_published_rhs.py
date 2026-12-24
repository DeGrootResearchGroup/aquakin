"""``asm2d_tud`` computes the TUD model as published: every process rate,
stoichiometric coefficient and dC/dt of ``tests/published/asm2d_tud.py``, a
transcription of Meijer (2004) Appendix III with Hauduc et al. (2010)'s
corrections, written from the thesis before reading the model file (#1739).
"""

import pytest

import aquakin
from tests.published import asm2d_tud as published
from tests.published_rhs import Correspondence, compare, idle_processes, planted_failures

SPECIES = ("S_O", "S_F", "S_A", "S_NH", "S_NO", "S_N2", "S_PO", "S_I", "S_HCO", "X_I", "X_S",
           "X_H", "X_PAO", "X_PP", "X_PHA", "X_GLY", "X_A", "X_TSS")

ASM2D_TUD = Correspondence(
    species={s: s.replace("_", "") for s in SPECIES},
    processes=dict(zip(published.PROCESSES, (
        "Aerobic_hydrolysis", "Anoxic_hydrolysis", "Anaerobic_hydrolysis",
        "Aerobic_growth_of_XH_on_SF", "Aerobic_growth_of_XH_on_SA",
        "Anoxic_growth_of_XH_on_SF", "Anoxic_growth_of_XH_on_SA", "Fermentation", "Lysis_1",
        "Anaerobic_storage_of_SA", "Anaerobic_maintenance", "Anoxic_storage_of_SA",
        "Anoxic_PHA_consumption", "Anoxic_storage_of_XPP", "Anoxic_glycogen_formation",
        "Anoxic_maintenance", "Aerobic_PHA_consumption", "Aerobic_storage_of_XPP",
        "Aerobic_glycogen_formation", "Aerobic_maintenance", "Aerobic_growth_of_XA", "Lysis_2",
    ), strict=True)),
    scale={"S_HCO": 1e-3},
    differences={
        "S_HCO in kmol/m3": "the thesis's bicarbonate is in mol/m3; the model's in kmol/m3",
        "temperature factors to six decimals": "the model writes each exp(c) rounded to six "
        "decimals",
        "printed yields": "the model uses Table 5's printed values of the PAO yields and "
        "Table 6b's of m_O and m_NO (0.06, 0.09) rather than their formulas in delta and "
        "alpha, and Y_PO^AN = 0.35 with no pH dependence (the formula's value at pH 7.0 "
        "is 0.348)",
        "exact nitrogen": "the model's nitrate and N2 coefficients use 40/14 and 64/14 "
        "where the thesis prints 2.86 and 4.57",
        "shared constants": "the model uses one K_Ac and one K_N for heterotrophs and PAO, "
        "where Tables 6a and 6b list each twice with one value",
        "floored stores": "the model's poly-P and glycogen formation divide by X_PP and "
        "X_GLY floored at 0.001 X_PAO, a guard that is the identity at these states",
    },
    options={
        "theta_decimals": 6, "rounded_yields": True,
        "shared": {"K_Ac_PAO": "K_Ac_H", "K_N_PAO": "K_N_H"},
    },
    stoich_options={"rounded_yields": True, "exact_nitrogen": True},
    parameters={
        "k_h": "qh", "K_X": "KX", "mu_H": "muH", "q_fe": "qfe", "b_H": "bH", "mu_A": "muA",
        "b_A": "bA", "q_Ac": "qAc", "m_AN": "mAN", "q_Ac_NO": "qAc_NO", "k_PHA": "qPHA",
        "k_GLY": "qGLY", "k_PP": "qPP", "m_O": "mO", "m_NO": "mNO", "eta_NO_h": "etaNO_HYD",
        "eta_fe": "etafe", "K_O_h": "KO_HYD", "K_NO_h": "KNO_HYD", "eta_NO_H": "etaNO_H",
        "K_O_H": "KO_H", "K_F": "KF", "K_fe": "Kfe", "K_Ac_H": "Kac", "K_NO_H": "KNO_H",
        "K_N_H": "KN_H", "K_P_H": "KP_H", "K_HCO_H": "KHCO_H", "K_A_O": "KO_A",
        "K_NH_A": "KNH_A", "K_P_A": "KP_A", "g_PP": "gPP", "eta_NO_PAO": "etaNO_PAO", "K_PO": "KPO",
        "K_NO_PAO": "KNO_PAO", "K_O_PAO": "KO_PAO", "K_fPHA": "KfPHA", "K_P_PAO": "KP_PAO",
        "f_PP_max": "fPP_max", "f_GLY_max": "fGLY_max", "K_PP": "KPP", "K_GLY": "KGLY",
        "K_PHA": "KPHA", "K_fGLY": "KfGLY", "K_fPP": "KfPP", "K_HCO_PAO": "KHCO_PAO",
        "f_SI": "fSI", "Y_H": "YH", "f_XI_H": "fXI_H", "Y_A": "YA", "f_XI_A": "fXI_A",
        "Y_SA_AN": "YSA_AN", "Y_PO_NO": "YPO_NO", "Y_SA_NO": "YSA_NO", "Y_PHA_NO": "YPHA_NO",
        "Y_GLY_NO": "YGLY_NO", "Y_PP_NO": "YPP_NO", "Y_PHA_O": "YPHA_O", "Y_GLY_O": "YGLY_O",
        "Y_PP_O": "YPP_O", "Y_PO_AN": "YPO_AN",
        **{f"i_{k}": f"i{k}" for k in ("N_SI", "N_SF", "N_XI", "N_XS", "N_BM", "P_SI", "P_SF",
                                       "P_XI", "P_XS", "P_BM", "TSS_XI", "TSS_XS", "TSS_BM",
                                       "TSS_PP", "TSS_PHA", "TSS_GLY")},
    },
)

#: States where the switches sit away from 0 and 1 (the PAO stores below
#: their maximum fractions, so poly-P and glycogen formation run forwards).
STATES = [
    {"S_O": 0.3, "S_F": 6.0, "S_A": 3.0, "S_NH": 0.08, "S_NO": 0.6, "S_N2": 5.0, "S_PO": 0.5,
     "S_I": 30.0, "S_HCO": 0.15, "X_I": 1000.0, "X_S": 120.0, "X_H": 1500.0, "X_PAO": 900.0,
     "X_PP": 150.0, "X_PHA": 40.0, "X_GLY": 200.0, "X_A": 100.0, "X_TSS": 3800.0},
    {"S_O": 0.08, "S_F": 15.0, "S_A": 8.0, "S_NH": 0.03, "S_NO": 0.3, "S_N2": 5.0, "S_PO": 2.0,
     "S_I": 30.0, "S_HCO": 0.05, "X_I": 1000.0, "X_S": 300.0, "X_H": 1200.0, "X_PAO": 1100.0,
     "X_PP": 250.0, "X_PHA": 120.0, "X_GLY": 300.0, "X_A": 80.0, "X_TSS": 4000.0},
    {"S_O": 0.7, "S_F": 2.0, "S_A": 1.0, "S_NH": 1.5, "S_NO": 1.2, "S_N2": 5.0, "S_PO": 0.02,
     "S_I": 30.0, "S_HCO": 0.008, "X_I": 1000.0, "X_S": 60.0, "X_H": 1600.0, "X_PAO": 800.0,
     "X_PP": 60.0, "X_PHA": 15.0, "X_GLY": 120.0, "X_A": 120.0, "X_TSS": 3700.0},
]


def test_the_yield_formulas_give_the_printed_yields():
    """Table 5's formulas in delta and alpha give its printed values to one
    unit of their last decimal (Y_PO^AN at pH 7), and Table 6b's m_O and m_NO
    theirs: the transcription reads the formulas as the author meant. (The
    thesis truncates some: Y_PP^O's 4.4268 is printed 4.42.)"""
    got = published.yields(published.STOICHIOMETRIC)
    for name, printed in published.PRINTED_YIELDS.items():
        assert got[name] == pytest.approx(printed, abs=0.01), name
    k = published.kinetic_constants(20.0)
    for name, printed in published.PRINTED_MAINTENANCE.items():
        assert k[name] == pytest.approx(printed, abs=0.01), name


@pytest.mark.verifies(
    "asm2d_tud",
    source="Meijer 2004, PhD thesis, Tables 6a, 6b, 7a and 7b",
    against="published_equations",
    scope="full",
)
@pytest.mark.parametrize("scaled", [False, True], ids=["defaults", "scaled"])
@pytest.mark.parametrize("T", [10.0, 15.0, 20.0])
@pytest.mark.parametrize("state", range(len(STATES)))
def test_asm2d_tud_computes_the_published_rates_and_right_hand_side(T, state, scaled):
    compare(aquakin.load_model("asm2d_tud"), published, ASM2D_TUD, STATES[state], T, scaled)


#: Errors planted in the model file that conserve mass; the first two are
#: Hauduc's errata put back.
PLANTED = {
    "printed K_A in anaerobic storage": (
        'Monod_SA: "monod([SA], Kac)"', 'Monod_SA: "monod([SA], KF)"'
    ),
    "printed oxygen constant in autotrophic growth": (
        'Monod_SO_A: "monod([SO], KO_A)"', 'Monod_SO_A: "monod([SO], KO_H)"'
    ),
    "swapped biomass": ('rate: "bA * [XA]"', 'rate: "bA * [XH]"'),
    "the heterotrophs' phosphate affinity in autotrophic growth": (
        'Monod_SPO_A: "monod([SPO], KP_A)"', 'Monod_SPO_A: "monod([SPO], KP_H)"'
    ),
    "g_PP dropped": ('Monod_SO_PP: "monod([SO], gPP * KO_PAO)"', 'Monod_SO_PP: "monod([SO], KO_PAO)"'),
}


@pytest.mark.parametrize("plant", sorted(PLANTED))
def test_the_comparison_fails_on_a_planted_error(tmp_path, plant):
    old, new = PLANTED[plant]
    failures = planted_failures(
        "asm2d_tud", old, new, tmp_path, published, ASM2D_TUD, STATES, (10.0, 20.0)
    )
    assert failures > 0, f"the planted {plant} passed the comparison"


def test_every_process_runs_in_some_state():
    """A process with a zero rate in every state is compared only as 0 = 0."""
    assert not idle_processes(published, ASM2D_TUD, STATES)
