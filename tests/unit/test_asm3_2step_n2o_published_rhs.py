"""``asm3_2step_n2o``'s five AOB processes are Pocquet et al. (2016)'s
two-pathway model: every rate, stoichiometric coefficient and dC/dt of
``tests/published/pocquet_n2o.py``, transcribed from the paper before
reading the model file (#1739). The processes it inherits are
``asm3_2step``'s, checked by that model's test (#1749). The paper's matrix
has no alkalinity; the model's is compared with each reaction's charge
(``pocquet_n2o.rows``). The TSS the model adds is not in the paper.

``asm3_2step_n2o_nhx`` is the same but for its AMO step, Monod in total
ammonium with SUMO's affinity (0.7 g N/m3) where the paper's is in free
ammonia: a deliberate departure its model file gives the reason for, named
below and reproduced in the comparison. Its other four processes are
compared with Pocquet's as they stand.
"""

import dataclasses

import pytest

import aquakin
from tests.published import pocquet_n2o as published
from tests.published_rhs import Correspondence, compare, idle_processes, planted_failures

MODEL = "asm3_2step_n2o"

PROCESSES = {
    "AMO": "AOB_NH3_oxidation_to_NH2OH",
    "HAO_growth": "AOB_NH2OH_oxidation_to_NO_growth",
    "HAO_NO": "AOB_NO_oxidation_to_NO2",
    "N2O_NN": "AOB_N2O_production_NN_pathway",
    "N2O_ND": "AOB_N2O_production_ND_pathway",
}


def _correspondence(name=MODEL):
    model = aquakin.load_model(name)
    corr = Correspondence(
        species={"S_NH": "SNH4", "S_NH2OH": "SNH2OH", "S_NO": "SNO", "S_NO2": "SNO2",
                 "S_N2O": "SN2O", "S_O2": "SO2", "X_AOB": "XAOB", "S_ALK": "SALK"},
        processes=PROCESSES,
        scale={"S_ALK": 1e-3},
        differences={
            "temperature factor to six decimals": "exp(0.094) written as 1.098560",
            "growth's ammonium switch": "1e-9 g N/m3 for Table 3 footnote's 1e-12 (a "
            "near-step switch either way)",
            "q's are parameters": "q_AMO and q_HAO are parameters set to mu/Y (5.20 1/d) "
            "rather than computed from mu and Y",
            "zero Celsius": "273.15 K in the two equilibria, where Hiatt & Grady's Eqs 3 "
            "and 5 print 273",
            "free nitrous acid as a fraction": "NO2 / (1 + K_A 10^pH), the acid's exact "
            "share (pH_switch), where Hiatt & Grady's Eqs 4 and 5 print NO2 / (K_A 10^pH)",
        },
        options={"theta_decimals": 6, "nh_floor": 1e-9, "own_q": True, "zero_celsius": 273.15,
                 "plus_one": True},
        parameters={
            "mu_AOB": "muAOB", "Y_AOB": "YAOB", "i_NBM": "iN_BM", "eta_ND": "eta_AOB_ND",
            "eta_NN": "eta_AOB_NN", "K_NH3_AOB": "K_NH3_AOB", "K_NH2OH": "K_NH2OH_AOB",
            "K_HNO2": "K_HNO2_AOB", "K_NO_HAO": "K_NO_AOB_HAO", "K_NO_NN": "K_NO_AOB_NN",
            "K_I_O2": "KI_O2_AOB", "K_O2_ND": "K_O2_AOB_ND", "K_O2_1": "K_O2_AOB_1",
            "K_O2_2": "K_O2_AOB_2", "q_AMO": "q_AOB_AMO", "q_HAO": "q_AOB_HAO",
        },
        extra=tuple(r for r in model.reaction_names if r not in PROCESSES.values()),
    )
    if name == MODEL:
        return corr
    parameters = {k: v for k, v in corr.parameters.items() if k != "K_NH3_AOB"}
    return dataclasses.replace(
        corr,
        differences={**corr.differences, "AMO on total ammonium": "Monod in SNH4 with "
                     "K_NHx_AOB = 0.7 g N/m3 (SUMO2 / Sumo4N) for the paper's free ammonia "
                     "with K_NH3 = 0.20 g N/m3, as the model's description explains"},
        options={**corr.options, "amo_on_total": 0.7},
        parameters={**parameters, "K_NHx": "K_NHx_AOB"},
    )


#: States with every switch away from 0 and 1 (oxygen near K_O2,AOB,2 and
#: K_O2,ND; NO near K_NO,NN; nitrite giving free nitrous acid near K_HNO2).
#: The operating pH, a model condition passed to both sides.
CONDITIONS = {"pH": 7.5}

STATES = [
    {"S_NH": 8.0, "S_NH2OH": 0.5, "S_NO": 0.006, "S_NO2": 20.0, "S_N2O": 0.1, "S_O2": 0.8,
     "X_AOB": 80.0, "S_ALK": 5.0},
    {"S_NH": 2.0, "S_NH2OH": 1.5, "S_NO": 0.02, "S_NO2": 60.0, "S_N2O": 0.2, "S_O2": 0.3,
     "X_AOB": 120.0, "S_ALK": 5.0},
    {"S_NH": 25.0, "S_NH2OH": 0.2, "S_NO": 0.0005, "S_NO2": 5.0, "S_N2O": 0.05, "S_O2": 1.5,
     "X_AOB": 60.0, "S_ALK": 5.0},
]


@pytest.mark.verifies(
    "asm3_2step_n2o",
    source="Pocquet et al. 2016, the two-pathway AOB model",
    against="published_equations",
    scope="full",
)
@pytest.mark.parametrize("scaled", [False, True], ids=["defaults", "scaled"])
@pytest.mark.parametrize("T", [10.0, 15.0, 20.0])
@pytest.mark.parametrize("state", range(len(STATES)))
def test_the_n2o_processes_are_pocquets(T, state, scaled):
    compare(aquakin.load_model(MODEL), published, _correspondence(), STATES[state], T, scaled,
            CONDITIONS)


NHX = "asm3_2step_n2o_nhx"


@pytest.mark.verifies(
    "asm3_2step_n2o_nhx",
    source="Pocquet et al. 2016, the two-pathway AOB model, with the AMO step on total ammonium",
    against="published_equations",
    scope="full",
)
@pytest.mark.parametrize("scaled", [False, True], ids=["defaults", "scaled"])
@pytest.mark.parametrize("T", [10.0, 15.0, 20.0])
@pytest.mark.parametrize("state", range(len(STATES)))
def test_the_total_ammonium_variant_s_n2o_processes_are_pocquets(T, state, scaled):
    compare(aquakin.load_model(NHX), published, _correspondence(NHX), STATES[state], T, scaled,
            CONDITIONS)


#: Errors planted in the model file: each must fail the comparison.
PLANTED = {
    "swapped NO affinity": (
        "monod([SNO], K_NO_AOB_NN) * [XAOB]", "monod([SNO], K_NO_AOB_HAO) * [XAOB]"
    ),
    "free nitrous acid as total nitrite": (
        'S_HNO2: "[SNO2] * pH_switch(pKa_HNO2)"', 'S_HNO2: "[SNO2]"'
    ),
    "NN stoichiometry": ("      SNO: -4.0", "      SNO: -2.0"),
    "the AMO alkalinity": ('SALK: "(-1) * iCharge_SNHx"', 'SALK: "(-2) * iCharge_SNHx"'),
    "the fixed nitrous acid pKa (#1755)": (
        'pKa_HNO2: "2300.0 / ({T} * 2.302585092994046)"', 'pKa_HNO2: "3.4"'
    ),
    "the theta digit slip (#1755)": (
        "transform: positive_log, temperature: {theta: 1.098560, ref_T: 293.15}}\n  # Maximum",
        "transform: positive_log, temperature: {theta: 1.098566, ref_T: 293.15}}\n  # Maximum",
    ),
}


@pytest.mark.parametrize("plant", sorted(PLANTED))
def test_the_comparison_fails_on_a_planted_error(tmp_path, plant):
    old, new = PLANTED[plant]
    failures = planted_failures(MODEL, old, new, tmp_path, published, _correspondence(), STATES,
                                (10.0, 20.0), [CONDITIONS] * len(STATES))
    assert failures > 0, f"the planted {plant} passed the comparison"


#: An error planted in the total-ammonium variant's own AMO step.
NHX_PLANTED = {
    "the AMO affinity": ("monod([SNH4], K_NHx_AOB)", "monod([SNH4], K_NH2OH_AOB)"),
}


@pytest.mark.parametrize("plant", sorted(NHX_PLANTED))
def test_the_variant_s_comparison_fails_on_a_planted_error(tmp_path, plant):
    old, new = NHX_PLANTED[plant]
    failures = planted_failures(NHX, old, new, tmp_path, published, _correspondence(NHX), STATES,
                                (10.0, 20.0), [CONDITIONS] * len(STATES))
    assert failures > 0, f"the planted {plant} passed the comparison"


@pytest.mark.parametrize("name", [MODEL, NHX])
def test_every_process_runs_in_some_state(name):
    """A process with a zero rate in every state is compared only as 0 = 0."""
    assert not idle_processes(published, _correspondence(name), STATES)
