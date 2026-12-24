"""``asm2d`` computes ASM2d as published: every process rate, stoichiometric
coefficient and dC/dt of ``tests/published/asm2d.py``, a transcription of
Henze et al. (2000)'s tables with Hauduc et al. (2010)'s corrections, written
before reading the model file (#1739).
"""

import numpy as np
import pytest

import aquakin
from tests.published import asm2d as published
from tests.published_rhs import (
    RTOL,
    Correspondence,
    compare,
    idle_processes,
    model_state,
    model_terms,
    planted_failures,
)

#: The model writes each temperature factor (k20 / k10)^(1/10) to five or six
#: decimals.
THETA = {
    "K_h": 1.04138, "mu_H": 1.071773, "q_fe": 1.071773, "b_H": 1.071773, "q_PHA": 1.04138,
    "q_PP": 1.04138, "mu_PAO": 1.04086, "b_PAO": 1.071773, "b_PP": 1.071773, "b_PHA": 1.071773,
    "mu_AUT": 1.110691, "b_AUT": 1.116123,
}

ASM2D = Correspondence(
    species={s: s.replace("_", "") for s in published.SPECIES},
    processes=dict(zip(published.PROCESSES, (
        "Aerobic_hydrolysis", "Anoxic_hydrolysis", "Anaerobic_hydrolysis",
        "Aerobic_growth_on_SF", "Aerobic_growth_on_SA", "Anoxic_growth_on_SF",
        "Anoxic_growth_on_SA", "Fermentation", "Lysis_1", "Storage_of_XPHA",
        "Aerobic_storage_of_XPP", "Anoxic_storage_of_XPP", "Aerobic_growth_of_XPAO",
        "Anoxic_growth_of_XPAO", "Lysis_of_XPAO", "Lysis_of_XPP", "Lysis_of_XPHA",
        "Aerobic_growth_of_XAUT", "Lysis_2", "Precipitation", "Redissolution",
    ), strict=True)),
    scale={"S_ALK": 1e-3},
    differences={
        "S_ALK in kmol/m3": "the report's alkalinity is in mol/m3; the model's in kmol/m3",
        "rounded temperature factors": "the model writes each theta to five or six decimals",
        "shared constants": "the model has one f_XI for the three biomasses, where the report "
        "lists it per group with one value",
        "positivity limiter": "dC/dt runs each process at S/threshold of its rate when a "
        "species it consumes is below 1e-3 g/m3, or 1e-3 mol/m3 for alkalinity: the identity "
        "at these states",
        "metal molar masses": "the ferric hydroxide and phosphate per g P are 106.8/31 and "
        "150.8/31, where Table 3.6 prints 3.45 and 4.87 (0.15 % apart)",
    },
    options={"theta": THETA},
    stoich_options={"shared": {"f_XI_P": "f_XI_H", "f_XI_A": "f_XI_H"}, "exact_metal": True},
    parameters={
        "K_h": "Kh", "mu_H": "muH", "q_fe": "qfe", "b_H": "bH", "q_PHA": "qPHA", "q_PP": "qPP",
        "mu_PAO": "muPAO", "b_PAO": "bPAO", "b_PP": "bPP", "b_PHA": "bPHA", "mu_AUT": "muAUT",
        "b_AUT": "bAUT", "k_PRE": "kPRE", "k_RED": "kRED",
        "eta_NO3_h": "etaNO3_HYD", "eta_fe": "etafe", "K_O2_h": "KO2_HYD", "K_NO3_h": "KNO3_HYD",
        "K_X": "KX", "eta_NO3_H": "etaNO3_H", "K_O2_H": "KO2_H", "K_F": "KF", "K_fe": "Kfe",
        "K_A_H": "KA_H", "K_NO3_H": "KNO3_H", "K_NH4_H": "KNH4_H", "K_P_H": "KP_H",
        "K_ALK_H": "KALK_H", "eta_NO3_P": "etaNO3_PAO", "K_O2_P": "KO2_PAO",
        "K_NO3_P": "KNO3_PAO", "K_A_P": "KA_PAO", "K_NH4_P": "KNH4_PAO", "K_PS": "KPS",
        "K_P_P": "KP_PAO", "K_ALK_P": "KALK_PAO", "K_PP": "KPP", "K_MAX": "KMAX",
        "K_IPP": "KiPP", "K_PHA": "KPHA", "K_O2_A": "KO2_AUT", "K_NH4_A": "KNH4_AUT",
        "K_P_A": "KP_AUT", "K_ALK_A": "KALK_AUT", "K_ALK_pre": "KALK_PRE",
        "Y_H": "YH", "f_XI_H": "fXI", "Y_PAO": "YPAO", "Y_PO4": "YPO4", "Y_PHA": "YPHA",
        "Y_A": "YAUT", "i_TSS_PP": "iTSS_XPP", "i_TSS_PHA": "iTSS_XPHA",
        **{f"i_{k}": f"i{k}" for k in ("N_SF", "N_XI", "N_XS", "N_BM", "P_SF", "P_XI", "P_XS",
                                       "P_BM", "TSS_XI", "TSS_XS", "TSS_BM")},
    },
)

_SOLIDS = {"X_I": 1000.0, "X_H": 1500.0, "X_AUT": 100.0, "X_TSS": 4000.0, "S_I": 30.0, "S_N2": 5.0}
#: States where the switches sit away from 0 and 1, poly-phosphate below its
#: maximum fraction of the PAO, and metal present.
STATES = [
    {**_SOLIDS, "S_O2": 0.3, "S_F": 6.0, "S_A": 3.0, "S_NH4": 0.08, "S_NO3": 0.6, "S_PO4": 0.03,
     "S_ALK": 1.2, "X_S": 120.0, "X_PAO": 900.0, "X_PP": 270.0, "X_PHA": 8.0, "X_MeOH": 20.0,
     "X_MeP": 30.0},
    {**_SOLIDS, "S_O2": 0.08, "S_F": 15.0, "S_A": 8.0, "S_NH4": 0.03, "S_NO3": 0.3, "S_PO4": 0.4,
     "S_ALK": 1.05, "X_S": 300.0, "X_PAO": 1100.0, "X_PP": 15.0, "X_PHA": 20.0, "X_MeOH": 5.0,
     "X_MeP": 60.0},
    {**_SOLIDS, "S_O2": 0.7, "S_F": 2.0, "S_A": 1.0, "S_NH4": 1.5, "S_NO3": 1.2, "S_PO4": 0.01,
     "S_ALK": 1.5, "X_S": 60.0, "X_PAO": 800.0, "X_PP": 264.0, "X_PHA": 4.0, "X_MeOH": 40.0,
     "X_MeP": 10.0},
]

#: Table 4.4, "an example of a stoichiometric matrix for ASM2d", the
#: coefficients the other tables leave to conservation, as printed.
WORKED = {
    "aerobic_hydrolysis": {"S_NH4": 0.01, "S_ALK": 0.001, "X_TSS": -0.75},
    "aerobic_growth_SF": {"S_O2": -0.60, "S_NH4": -0.022, "S_PO4": -0.004, "S_ALK": -0.001,
                          "X_TSS": 0.90},
    "aerobic_growth_SA": {"S_O2": -0.60, "S_NH4": -0.07, "S_PO4": -0.02, "S_ALK": 0.021},
    "anoxic_growth_SF": {"S_N2": 0.21, "S_NO3": -0.21, "S_ALK": 0.014},
    "anoxic_growth_SA": {"S_N2": 0.21, "S_NO3": -0.21, "S_ALK": 0.036},
    "fermentation": {"S_NH4": 0.03, "S_PO4": 0.01, "S_ALK": -0.014},
    "lysis_H": {"S_NH4": 0.031, "S_PO4": 0.01, "S_ALK": 0.002, "X_TSS": -0.15},
    "storage_PHA": {"S_PO4": 0.40, "S_ALK": 0.009, "X_TSS": -0.69},
    "aerobic_storage_PP": {"S_O2": -0.20, "S_PO4": -1.0, "S_ALK": 0.016, "X_TSS": 3.11},
    "anoxic_storage_PP": {"S_N2": 0.07, "S_NO3": -0.07, "S_ALK": 0.021, "X_TSS": 3.11},
    "aerobic_growth_PAO": {"S_O2": -0.60, "S_NH4": -0.07, "S_ALK": -0.004, "X_TSS": -0.06},
    "anoxic_growth_PAO": {"S_N2": 0.21, "S_NO3": -0.21, "S_ALK": 0.011, "X_TSS": -0.06},
    "lysis_PP": {"S_PO4": 1.0, "S_ALK": -0.016, "X_TSS": -3.23},
    "lysis_PHA": {"S_A": 1.0, "S_ALK": -0.016, "X_TSS": -0.60},
    "growth_AUT": {"S_O2": -18.0, "S_NH4": -4.24, "S_NO3": 4.17, "S_PO4": -0.02, "S_ALK": -0.60,
                   "X_TSS": 0.90},
    "precipitation": {"S_PO4": -1.0, "S_ALK": 0.048, "X_TSS": 1.42},
}


def test_the_balances_give_the_reports_worked_matrix():
    """The conservation rows close as the authors closed them: Table 4.4's
    printed values, to one unit of their last decimal (the lysis ammonium,
    0.07 - 0.1 x 0.02 - 0.9 x 0.04 = 0.032, is printed 0.031)."""
    M = published.stoichiometry()
    for process, printed in WORKED.items():
        row = M[published.PROCESSES.index(process)]
        for species, value in printed.items():
            unit = 10.0 ** -len(str(value).partition(".")[2])
            got = row[published.SPECIES.index(species)]
            assert got == pytest.approx(value, abs=1.001 * unit), (process, species)


def test_every_process_runs_at_some_state():
    assert idle_processes(published, ASM2D, STATES) == []


@pytest.mark.verifies(
    "asm2d",
    source="Henze et al. 2000, IWA STR No. 9, ASM2d tables",
    against="published_equations",
    scope="full",
)
@pytest.mark.parametrize("scaled", [False, True], ids=["defaults", "scaled"])
@pytest.mark.parametrize("T", [10.0, 15.0, 20.0])
@pytest.mark.parametrize("state", range(len(STATES)))
def test_asm2d_computes_the_published_rates_and_right_hand_side(T, state, scaled):
    compare(aquakin.load_model("asm2d"), published, ASM2D, STATES[state], T, scaled)


@pytest.mark.parametrize("T", [10.0, 20.0])
@pytest.mark.parametrize("S_ALK", [0.05, 0.15, 0.6])
@pytest.mark.parametrize("state", range(len(STATES)))
def test_asm2d_is_the_published_model_at_low_alkalinity(T, state, S_ALK):
    """Around the alkalinity constants (0.1 and 0.5 mol/m3) dC/dt too is the
    published one: the positivity limiter does not slow the processes that
    consume alkalinity a second time (#1761)."""
    c = {**STATES[state], "S_ALK": S_ALK}
    compare(aquakin.load_model("asm2d"), published, ASM2D, c, T)


@pytest.mark.parametrize("T", [10.0, 20.0])
@pytest.mark.parametrize("S_ALK", [0.05, 0.15, 0.6])
@pytest.mark.parametrize("state", range(len(STATES)))
def test_the_rates_are_the_published_ones_at_low_alkalinity(T, state, S_ALK):
    """Around the alkalinity constants (0.1 and 0.5 mol/m3) the process rates
    are the published ones, before the positivity limiter acts on them."""
    c = {**STATES[state], "S_ALK": S_ALK}
    model = aquakin.load_model("asm2d")
    got, _, _ = model_terms(model, model_state(model, published, ASM2D, c), T)
    want = published.rates(c, T, **ASM2D.options)
    for process, rate in zip(published.PROCESSES, want, strict=True):
        assert got[ASM2D.processes[process]] == pytest.approx(rate, rel=RTOL), process


def test_inert_solubles_released_by_hydrolysis_carry_their_nutrients(monkeypatch):
    """f_SI and i_P,SI are 0 by default, so scaling cannot move them and the
    inert solubles' nutrients drop out of the comparison above; set them."""
    set_ = {"f_SI": 0.1, "i_N_SI": 0.013, "i_P_SI": 0.002}
    for name, value in set_.items():
        monkeypatch.setitem(published.STOICHIOMETRIC, name, value)
    model = aquakin.load_model("asm2d")
    params = model.parameter_values({n.replace("i_", "i").replace("f_", "f"): v
                                     for n, v in set_.items()})
    got = np.asarray(model.compute_stoich(params))
    want = published.stoichiometry(**ASM2D.stoich_options)
    for process in published.PROCESSES[:3]:
        row = got[model.reaction_names.index(ASM2D.processes[process])]
        for n, species in enumerate(published.SPECIES):
            expected = want[published.PROCESSES.index(process), n] * ASM2D.scale.get(species, 1.0)
            assert row[model.species.index(ASM2D.species[species])] == pytest.approx(
                expected, rel=1e-12, abs=1e-15), (process, species)


#: Errors planted in the model file that conserve mass; the first two put
#: printed errata back.
PLANTED = {
    "printed K_F in fermentation": ('Monod_SF: "monod([SF], Kfe)"', 'Monod_SF: "monod([SF], KF)"'),
    "printed K_PP in poly-P inhibition": (
        "/ (KiPP + KMAX - safe_div([XPP], [XPAO]))\"", "/ (KPP + KMAX - safe_div([XPP], [XPAO]))\""
    ),
    "swapped oxygen constant": (
        'Monod_SO2_AUT: "monod([SO2], KO2_AUT)"', 'Monod_SO2_AUT: "monod([SO2], KO2_H)"'
    ),
    "swapped biomass": ('rate: "bAUT * [XAUT]"', 'rate: "bAUT * [XH]"'),
    "the heterotrophs' phosphate affinity in nitrifier growth": (
        'Monod_SPO4_AUT: "monod([SPO4], KP_AUT)"', 'Monod_SPO4_AUT: "monod([SPO4], KP_H)"'
    ),
}


@pytest.mark.parametrize("plant", sorted(PLANTED))
def test_the_comparison_fails_on_a_planted_error(tmp_path, plant):
    old, new = PLANTED[plant]
    failures = planted_failures(
        "asm2d", old, new, tmp_path, published, ASM2D, STATES, (10.0, 20.0)
    )
    assert failures > 0, f"the planted {plant} passed the comparison"
