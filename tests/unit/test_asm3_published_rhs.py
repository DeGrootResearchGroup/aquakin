"""``asm3`` computes ASM3 as published: every process rate, stoichiometric
coefficient and dC/dt of ``tests/published/asm3.py``, a transcription of
Gujer et al. (1999) in the corrected form of Henze et al. (2000) written from
the papers before reading the model file (#1739).

The states put every switching function away from 0 and 1 (each listed state
covers the switches the others leave near saturation), and the temperatures
are the two the paper tabulates its constants at, plus one between them.
"""

from pathlib import Path

import pytest

import aquakin
from tests.published import asm3 as published
from tests.published_rhs import Correspondence, compare, idle_processes

ASM3 = Correspondence(
    species={
        "S_O2": "SO2", "S_I": "SI", "S_S": "SS", "S_NH4": "SNH4", "S_N2": "SN2",
        "S_NOX": "SNOX", "S_ALK": "SALK", "X_I": "XI", "X_S": "XS", "X_H": "XH",
        "X_STO": "XSTO", "X_A": "XA", "X_SS": "XSS",
    },
    processes={
        "hydrolysis": "Hydrolysis",
        "aerobic_storage": "Aerobic_storage_of_XSTO",
        "anoxic_storage": "Anoxic_storage_of_XSTO",
        "aerobic_growth_H": "Aerobic_growth_of_XH",
        "anoxic_growth_H": "Anoxic_growth_of_XH_denitrification",
        "aerobic_endogenous_H": "Aerobic_endogenous_respiration_of_XH",
        "anoxic_endogenous_H": "Anoxic_endogenous_respiration_of_XH",
        "aerobic_respiration_STO": "Aerobic_respiration_of_XSTO",
        "anoxic_respiration_STO": "Anoxic_respiration_of_XSTO",
        "aerobic_growth_A": "Growth_of_autotrophic_nitrifying_organisms",
        "aerobic_endogenous_A": "Aerobic_endogenous_respiration_of_XA",
        "anoxic_endogenous_A": "Anoxic_endogenous_respiration_of_XA",
    },
    scale={"S_ALK": 1e-3},
    differences={
        "S_ALK in kmol/m3": "the paper's alkalinity is in mol HCO3-/m3; the model's in "
        "kmol/m3, so its half-saturation constants and charge coefficients are 1e-3 "
        "of the paper's",
        "temperature factors to six decimals": "the model writes each Arrhenius factor "
        "(k20/k10)^(1/10) as a number rounded to six decimals, so its 10 degC "
        "constants are the paper's to a few parts in a million (kH's 1.04138 for "
        "1.5**0.1 = 1.0413797...)",
    },
    options={"theta_decimals": 6},
    parameters={
        "k_H": "kH", "K_X": "KX", "k_STO": "qSTO", "eta_NOX": "etaNOX", "K_O2": "KO2",
        "K_NOX": "KNOX", "K_S": "KS", "K_STO": "KSTO", "mu_H": "muH", "K_NH4": "KNH4",
        "K_ALK": "KALK", "b_H_O2": "bH_O2", "b_H_NOX": "bH_NOX", "b_STO_O2": "bSTO_O2",
        "b_STO_NOX": "bSTO_NOX", "mu_A": "muA", "K_A_NH4": "KA_NH4", "K_A_O2": "KA_O2",
        "K_A_ALK": "KA_ALK", "b_A_O2": "bA_O2", "b_A_NOX": "bA_NOX",
        "f_SI": "fSI", "Y_STO_O2": "YSTO_O2", "Y_STO_NOX": "YSTO_NOX", "Y_H_O2": "YH_O2",
        "Y_H_NOX": "YH_NOX", "Y_A": "YA", "f_XI": "fXI", "i_N_SI": "iN_SI", "i_N_SS": "iN_SS",
        "i_N_XI": "iN_XI", "i_N_XS": "iN_XS", "i_N_BM": "iN_BM", "i_SS_XI": "iSS_XI",
        "i_SS_XS": "iSS_XS", "i_SS_BM": "iSS_BM", "i_SS_STO": "iSS_STO",
    },
)

#: States (the paper's names and units) where each switch is away from 0 and
#: 1: oxygen between K_O2 = 0.2 and K_A,O2 = 0.5, then anoxic; ammonium at
#: the heterotrophs' K_NH4 = 0.01 and at the nitrifiers' K_A,NH4 = 1.
STATES = [
    {"S_O2": 0.3, "S_I": 30.0, "S_S": 3.0, "S_NH4": 0.02, "S_N2": 5.0, "S_NOX": 0.4,
     "S_ALK": 0.3, "X_I": 400.0, "X_S": 800.0, "X_H": 1000.0, "X_STO": 500.0,
     "X_A": 100.0, "X_SS": 2000.0},
    {"S_O2": 0.05, "S_I": 30.0, "S_S": 1.0, "S_NH4": 1.5, "S_N2": 5.0, "S_NOX": 1.2,
     "S_ALK": 0.6, "X_I": 400.0, "X_S": 1500.0, "X_H": 1200.0, "X_STO": 900.0,
     "X_A": 80.0, "X_SS": 2500.0},
    {"S_O2": 0.8, "S_I": 30.0, "S_S": 6.0, "S_NH4": 0.006, "S_N2": 5.0, "S_NOX": 0.2,
     "S_ALK": 0.08, "X_I": 400.0, "X_S": 300.0, "X_H": 900.0, "X_STO": 200.0,
     "X_A": 120.0, "X_SS": 1800.0},
]


def test_the_transcription_reproduces_the_papers_numeric_matrix():
    """The transcription's matrix, solved from the conservation rows, is the
    paper's own numeric example (Henze et al. 2000, Table 8.4), which prints
    two decimals (three for alkalinity): a check that the transcription read
    the tables as their authors meant."""
    table_8_4 = {  # process: {compound: printed value}
        "hydrolysis": {"S_S": 1.0, "S_NH4": 0.01, "S_ALK": 0.001, "X_S": -1.0, "X_SS": -0.75},
        "aerobic_storage": {"S_O2": -0.15, "S_NH4": 0.03, "S_ALK": 0.002, "X_STO": 0.85,
                            "X_SS": 0.51},
        "anoxic_storage": {"S_N2": 0.07, "S_NOX": -0.07, "S_ALK": 0.007, "X_SS": 0.48},
        "aerobic_growth_H": {"S_O2": -0.60, "S_NH4": -0.07, "S_ALK": -0.005, "X_STO": -1.60},
        "anoxic_growth_H": {"S_N2": 0.30, "S_NOX": -0.30, "S_ALK": 0.016, "X_STO": -1.85,
                            "X_SS": -0.21},
        "aerobic_endogenous_H": {"S_O2": -0.80, "S_NH4": 0.066, "S_ALK": 0.005, "X_I": 0.20},
        "anoxic_endogenous_H": {"S_N2": 0.28, "S_NOX": -0.28, "S_ALK": 0.025},
        "aerobic_respiration_STO": {"S_O2": -1.0, "X_SS": -0.60},
        "anoxic_respiration_STO": {"S_N2": 0.35, "S_NOX": -0.35, "S_ALK": 0.025},
        "aerobic_growth_A": {"S_O2": -18.04, "S_NH4": -4.24, "S_NOX": 4.17, "S_ALK": -0.600,
                             "X_SS": 0.90},
        "aerobic_endogenous_A": {"S_O2": -0.80, "S_NH4": 0.066, "X_I": 0.20, "X_SS": -0.75},
        "anoxic_endogenous_A": {"S_N2": 0.28, "S_NOX": -0.28, "S_ALK": 0.025, "X_SS": -0.75},
    }
    matrix = published.stoichiometry()
    for process, row in table_8_4.items():
        j = published.PROCESSES.index(process)
        for compound, printed in row.items():
            got = matrix[j, published.SPECIES.index(compound)]
            # The table rounds; its aerobic growth row rounds 1/0.63 to 1.60
            # before deriving oxygen from it (-0.60 for -0.587).
            assert got == pytest.approx(printed, abs=0.016), (process, compound)


@pytest.mark.verifies(
    "asm3",
    source="Gujer et al. 1999 and Henze et al. 2000, ASM3 tables",
    against="published_equations",
    scope="full",
)
@pytest.mark.parametrize("scaled", [False, True], ids=["defaults", "scaled"])
@pytest.mark.parametrize("T", [10.0, 15.0, 20.0])
@pytest.mark.parametrize("state", range(len(STATES)))
def test_asm3_computes_the_published_rates_and_right_hand_side(T, state, scaled):
    """At the default constants, and with every constant moved by its own
    factor (``scaled``), so two the paper gives one value cannot be swapped."""
    compare(aquakin.load_model("asm3"), published, ASM3, STATES[state], T, scaled)


#: Errors planted in the model file, each of a kind that conserves COD and N
#: and so passes the continuity tests: the comparison must catch every one.
PLANTED = {
    "swapped biomass": ("rate: \"bA_O2 * Monod_SO2_A * [XA]\"", "rate: \"bA_O2 * Monod_SO2_A * [XH]\""),
    "wrong half-saturation": ("KS: {value: 2.0,", "KS: {value: 2.2,"),
    "sign": ("SALK: \"(-1) * iN_BM * iCharge_SNHx\"", "SALK: \"iN_BM * iCharge_SNHx\""),
    "heterotroph oxygen constant for nitrifiers": (
        "rate: \"bA_NOX * Monod_KA_O2 * Monod_SNOX * [XA]\"",
        "rate: \"bA_NOX * Monod_KO2 * Monod_SNOX * [XA]\"",
    ),
    "temperature correction": ("theta: 1.110691", "theta: 1.12"),
    "one constant for another of equal value": (
        "rate: \"bSTO_O2 * Monod_SO2 * [XSTO]\"", "rate: \"bH_O2 * Monod_SO2 * [XSTO]\""
    ),
}


@pytest.mark.parametrize("plant", sorted(PLANTED))
def test_the_comparison_fails_on_a_planted_error(tmp_path, plant):
    """Each planted error makes the comparison fail at some state and
    temperature: proof that a passing comparison says something."""
    old, new = PLANTED[plant]
    text = (Path(aquakin.__file__).parent / "models" / "asm3.yaml").read_text()
    assert text.count(old) == 1
    path = tmp_path / "asm3.yaml"
    path.write_text(text.replace(old, new))
    planted = aquakin.load_model_from_file(path)
    failures = 0
    for c in STATES:
        for T in (10.0, 15.0, 20.0):
            for scaled in (False, True):
                try:
                    compare(planted, published, ASM3, c, T, scaled)
                except AssertionError:
                    failures += 1
    assert failures > 0, f"the planted {plant} passed the comparison"


def test_every_process_runs_in_some_state():
    """A process with a zero rate in every state is compared only as 0 = 0."""
    assert not idle_processes(published, ASM3, STATES)


def test_a_process_that_never_runs_is_found():
    """With no nitrate in any state, the anoxic processes never run, and the
    check names them."""
    no_nitrate = [{**c, "S_NOX": 0.0} for c in STATES]
    idle = idle_processes(published, ASM3, no_nitrate)
    assert "anoxic_growth_H" in idle
    assert "aerobic_growth_H" not in idle
