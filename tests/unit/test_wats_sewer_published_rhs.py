"""``wats_sewer`` computes the WATS sewer process model as published: every
process rate, stoichiometric coefficient and dC/dt of
``tests/published/wats_sewer.py``, a transcription of Hvitved-Jacobsen,
Vollertsen & Nielsen (2013), Tables 9.1-9.4 and the equations they cite
(#1739).

The states put every switching function away from 0 and 1, with the DO and
nitrate near their saturation constants, the substrate near K_Sw and K_Sf,
X_S/X_Hw near K_X, and sulfide at a few g S/m3. The nutrients the model adds
are plentiful (``background``). The pH is the model's own, from its charge
balance at each state and temperature (``conditions``). The temperatures are 20 degC (where the constants are
given) and 12 and 25 degC.
"""

import jax.numpy as jnp
import pytest

import aquakin
from tests.published import wats_sewer as published
from tests.published_rhs import (
    Correspondence,
    compare,
    idle_processes,
    model_state,
    planted_failures,
)

A_V, X_BF = 5.0, 8.0

_SUBSTRATE = {"F": "SB", "A": "VFA"}
_PHASE = {"water": "bulk", "biofilm": "biofilm"}
_CONDITION = {"aer": "aer", "anox": "anox", "ana": "anae"}


def _model_reaction(name: str) -> str:
    """The model's reaction for a reference process."""
    parts = name.split("_")
    if parts[0] == "growth":  # growth_<cond>_<F|A>_<phase>
        return f"{parts[1]}_growth_{_SUBSTRATE[parts[2]]}_{_PHASE[parts[3]]}"
    if parts[0] == "hydrolysis":  # hydrolysis_<cond>_X_S<n>_<phase>
        return f"{_CONDITION[parts[1]]}_hydrolysis_XS{parts[3][-1]}_{_PHASE[parts[4]]}"
    if parts[0] == "maintenance":  # maintenance_<cond>_<F|A>_<part>
        return f"maint_{parts[1]}_{_SUBSTRATE[parts[2]]}_{parts[3]}"
    if parts[0] == "fermentation":
        return f"fermentation_{_PHASE[parts[1]]}"
    return _SULFUR[name]


_SULFUR = {
    "sulfide_formation_biofilm": "sulfate_reduction_biofilm",
    "sulfide_oxidation_chemical_water": "sulfide_chemoxidation_bulk",
    "sulfide_oxidation_biological_water": "sulfide_biooxidation_bulk",
    "sulfide_oxidation_biofilm": "sulfide_oxidation_biofilm",
}


WATS = Correspondence(
    species={"S_F": "S_B", "S_A": "S_VFA", "X_Hw": "X_BH", "X_S1": "X_S1", "X_S2": "X_S2",
             "S_O": "S_O", "S_NO3": "S_NO", "S_SII": "sumS"},
    processes={p: _model_reaction(p) for p in published.PROCESSES},
    differences={
        "anaerobic decay (Table 9.3, Eq. 6.23)": "not in the model; the book gives d_H,ana no "
        "value and applies it 'only if the biomass is exposed to long-term anaerobic "
        "conditions' (p. 250)",
        "anoxic constants": "the model ties the book's anoxic constants to the aerobic ones: "
        "mu_H,NO3 = eta_no mu_H (Eq. 5.28), q_m,NO3 = q_m (Eq. 5.29), eta_h,anox = eta_no "
        "(Eq. 5.31), and one anoxic yield for water and biofilm (Table 9.2); the reference "
        "is written with that tie",
        "fractional powers": "the model writes S^n as S (S + 1e-3)^(n - 1), so its derivative "
        "stays finite at S = 0 (Eqs 5.3, 5.13, 5.16, 5.30, 6.24)",
        "|pH_opt - pH|": "the model writes the absolute value of Eq. 5.15 as "
        "((pH - pH_opt)^2 + 1e-12)^0.5",
        "pH": "the model derives it from its charge balance (speciation:); the reference is "
        "given the model's pH, so the charge balance is not checked here",
        "sulfide formation's substrate": "Table 9.4 has no carbon column for it; the model "
        "takes 2 g COD of S_F per g S (eight electrons per sulfur)",
        "sulfate": "not compared: the model books the organic sulfur of each carbon row to it, "
        "which the book's tables do not have",
        "temperature coefficients": "the model uses one constant where the book gives one "
        "value twice: alpha_w (1.07) for chemical sulfide oxidation (p. 199), and alpha_s "
        "(1.03) for both sulfide formation (Eq. 6.24) and biofilm sulfide oxidation (p. 201)",
        "k_S(-II),ox,f": "site-specific in the book (Nielsen et al. 2005), with no value; the "
        "comparison runs at the shipped 2.0",
        "maintenance switch": "the book takes maintenance from S_S, or from X_Hw 'if S_S is not "
        "sufficiently available' (Table 9.1, note b); the model takes S_S / (0.1 + S_S) of it "
        "from S_S",
        "S_F / S_A split": "the book writes growth and maintenance against S_S = S_F + S_A "
        "without saying which is taken; the model takes each in proportion",
        "temperature of fermentation and anaerobic hydrolysis": "the book writes 'alpha' "
        "without an index (Eqs 6.21, 6.22); the model uses alpha_w",
        "nutrient columns": "the model adds ammonium, phosphate and inorganic carbon to the "
        "rows; the book's tables have none, so they are not compared",
    },
    options={"half_order_guard": 1e-3, "maintenance_K": 0.1, "abs_guard": 1e-12},
    stoich_options={"srb_cod_per_s": 2.0},
    parameters={
        "mu_H": "mu_h", "Y_Hw": "y_hw", "Y_Hf": "y_hf", "Y_H_NO3": "y_h_anox", "K_Sw": "k_sw",
        "K_Sf": "k_sf", "K_O": "k_o", "K_NO3": "k_no", "q_m": "q_m", "k_half": "k_12_o2",
        "k_half_NO3": "k_12_no", "eps": "eps", "k_h1": "k_h1", "k_h2": "k_h2", "K_X1": "k_x1",
        "K_X2": "k_x2", "eta_NO3": "eta_no", "eta_h_ana": "eta_an", "q_ferm": "q_ferm",
        "K_ferm": "k_fe", "alpha_w": "a_w", "alpha_f": "a_f",
        "a_SRB": "a_h2s", "alpha_s": "a_s", "k_H2S_c": "k_h2sc", "k_HS_c": "k_hsc",
        "pK_a1": "sulfide_chemoxidation_bulk.pKa", "k_b_pHopt": "k_sII_b_pHopt",
        "omega_b": "omega_sII_b", "pH_opt": "pH_optimum", "alpha_b": "a_sob", "n1": "n1",
        "n2": "n2", "k_ox_f": "k_sox_f", "RC_c": "RC_c", "RC_b": "RC_b",
    },
    # The nutrients the model adds, plentiful so no process is throttled by one.
    background={"S_NH": 10.0, "S_PO4": 3.0, "S_SO4": 10.0, "S_CO2": 50.0},
    temperature="degC",
)

STATES = [
    {"S_F": 1.1, "S_A": 0.9, "X_Hw": 20.0, "X_S1": 28.0, "X_S2": 11.0, "S_O": 0.05, "S_NO3": 0.7,
     "S_SII": 1.5},
    {"S_F": 4.0, "S_A": 2.5, "X_Hw": 35.0, "X_S1": 40.0, "X_S2": 25.0, "S_O": 0.12, "S_NO3": 0.4,
     "S_SII": 4.0},
    {"S_F": 0.3, "S_A": 0.15, "X_Hw": 12.0, "X_S1": 9.0, "X_S2": 7.0, "S_O": 0.03, "S_NO3": 1.1,
     "S_SII": 0.4},
]
TEMPERATURES = (12.0, 20.0, 25.0)


def conditions(model, c: dict, T: float) -> dict:
    """The conditions besides temperature at reference state ``c`` and ``T``:
    the biofilm's, and the pH the model derives from its charge balance."""
    params = model.default_parameters()
    cond = {"T": jnp.asarray([T]), "A_V": jnp.asarray([A_V]), "X_BF": jnp.asarray([X_BF])}
    pH = model.derived_condition_fn(model_state(model, published, WATS, c), params, cond, 0)["pH"]
    return {"A_V": A_V, "X_BF": X_BF, "pH": float(pH)}


@pytest.mark.verifies(
    "wats_sewer",
    source="Hvitved-Jacobsen et al. 2013, Tables 9.1-9.4",
    against="published_equations",
    scope="partial: the pH, which the reference takes from the model's own charge balance and the engine's acid-base constants",
)
@pytest.mark.parametrize("scaled", [False, True], ids=["defaults", "scaled"])
@pytest.mark.parametrize("T", TEMPERATURES)
@pytest.mark.parametrize("state", range(len(STATES)))
def test_wats_sewer_computes_the_published_carbon_processes(T, state, scaled):
    """At the default constants, and with every constant moved by its own
    factor (``scaled``), so two of equal value cannot be swapped."""
    model = aquakin.load_model("wats_sewer")
    c = STATES[state]
    compare(model, published, WATS, c, T, scaled, conditions(model, c, T))


def test_every_process_runs_at_some_compared_state():
    """No process is compared only as 0 = 0: each runs at some state and
    temperature."""
    model = aquakin.load_model("wats_sewer")
    idle = []
    for T in TEMPERATURES:
        idle.append(set(idle_processes(published, WATS, STATES, (T,),
                                       [conditions(model, c, T) for c in STATES])))
    assert not set.intersection(*idle)


def test_shipped_constants_lie_in_the_book_s_ranges():
    """Where Table 9.6 gives a range, the value the comparison runs at (the
    shipped default) lies inside it; the comparison itself is at those values."""
    model = aquakin.load_model("wats_sewer")
    defaults = model.default_parameters()
    for symbol, (low, high) in published.BOOK_RANGES.items():
        value = float(defaults[model.param_index[WATS.parameters[symbol]]])
        assert value == pytest.approx(published.CONSTANTS[symbol]), symbol
        assert low <= value <= high, (symbol, value, low, high)


#: Errors planted in the model file, each of a kind that conserves COD and N
#: and so passes the continuity tests: the comparison must catch every one.
PLANTED = {
    "swapped hydrolysis constants": (
        'rate: "k_h1 * monod_ratio([X_S1], [X_BH], k_x1) * monod([S_O], k_o) * [X_BH] * theta_w"',
        'rate: "k_h1 * monod_ratio([X_S1], [X_BH], k_x2) * monod([S_O], k_o) * [X_BH] * theta_w"',
    ),
    "biofilm growth on the water temperature factor": (
        'rate: "k_12_o2 * ho_SO_half * y_hf / (1.0 - y_hf) * [S_B] / (k_sf + [S_B] + [S_VFA]) * theta_f * {A_V}"',
        'rate: "k_12_o2 * ho_SO_half * y_hf / (1.0 - y_hf) * [S_B] / (k_sf + [S_B] + [S_VFA]) * theta_w * {A_V}"',
    ),
    "anoxic yield in an aerobic row": (
        'S_O: "(y_hf - 1.0) / y_hf"\n    S_NH: "0.0 - i_n_bio"\n    S_PO4: "0.0 - i_p_bio"\n    S_SO4: "0.0 - i_s_bio"',
        'S_O: "(y_h_anox - 1.0) / y_hf"\n    S_NH: "0.0 - i_n_bio"\n    S_PO4: "0.0 - i_p_bio"\n    S_SO4: "0.0 - i_s_bio"',
    ),
    "water saturation constant in the biofilm": (
        'rate: "k_12_o2 * ho_SO_half * y_hf / (1.0 - y_hf) * [S_VFA] / (k_sf + [S_B] + [S_VFA]) * theta_f * {A_V}"',
        'rate: "k_12_o2 * ho_SO_half * y_hf / (1.0 - y_hf) * [S_VFA] / (k_sw + [S_B] + [S_VFA]) * theta_f * {A_V}"',
    ),
    "H2S and HS- rate constants swapped": (
        'rate: "(k_h2sc * pH_switch(pKa) + k_hsc * (1.0 - pH_switch(pKa))) * ho_sumS_n1',
        'rate: "(k_hsc * pH_switch(pKa) + k_h2sc * (1.0 - pH_switch(pKa))) * ho_sumS_n1',
    ),
    "biological reaction coefficient for chemical oxidation": (
        'stoichiometry: {sumS: -1, S_SO4: 1, S_O: "-1.0 / RC_c"}',
        'stoichiometry: {sumS: -1, S_SO4: 1, S_O: "-1.0 / RC_b"}',
    ),
    "sulfide formation without its nitrate switch": (
        "rate: a_h2s * ho_srbsub_half * monod_inh([S_O], k_o) * monod_inh([S_NO], k_no) * theta_s",
        "rate: a_h2s * ho_srbsub_half * monod_inh([S_O], k_o) * theta_s",
    ),
    "water-phase pH factor dropped": (
        'rate: "k_sII_b_pHopt * f_sII_pH * ho_sumS_n1',
        'rate: "k_sII_b_pHopt * ho_sumS_n1',
    ),
    "fermentation without its oxygen switch": (
        'rate: "q_ferm * [S_B] / ([S_B] + k_fe) * monod_inh([S_O], k_o) * monod_inh([S_NO], k_no) * [X_BH] * theta_w"',
        'rate: "q_ferm * [S_B] / ([S_B] + k_fe) * monod_inh([S_NO], k_no) * [X_BH] * theta_w"',
    ),
}


@pytest.mark.parametrize("plant", sorted(PLANTED))
def test_the_comparison_fails_on_a_planted_error(tmp_path, plant):
    """Each planted error makes the comparison fail at some state and
    temperature: proof that a passing comparison says something."""
    old, new = PLANTED[plant]
    model = aquakin.load_model("wats_sewer")
    failures = sum(
        planted_failures("wats_sewer", old, new, tmp_path, published, WATS, STATES, (T,),
                         [conditions(model, c, T) for c in STATES])
        for T in TEMPERATURES
    )
    assert failures > 0, f"the planted {plant} passed the comparison"
