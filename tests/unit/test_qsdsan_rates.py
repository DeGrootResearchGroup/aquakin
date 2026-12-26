"""``asm1`` and ``adm1`` compute the process rates and coefficients of QSDsan,
an independent open-source simulator, apart from differences named here.

QSDsan's results are recorded in ``tests/published/qsdsan.json`` by
``scripts/record_qsdsan.py``, which needs QSDsan; this test does not. Both
programs run the same constants (their usual values, then each moved by up to
10 % so that two equal ones cannot stand in for each other) and the same states.
Agreement is to round-off, so every difference has to be named and allowed for:

- **oxygen equivalents**: ``asm1`` has 4.57 and 2.86 as printed in the published
  matrix, QSDsan the exact 32/7 and 20/7;
- **atomic weights**: QSDsan has 14.007 and 12.011 where the published models,
  and aquakin, have 14 and 12;
- **carbon contents** of ``adm1``'s organics: QSDsan computes most of them from
  a molecular formula, ``adm1`` has the published rounded values;
- **carbonate**: ``adm1``'s charge balance counts CO3 2-, which the published
  model and QSDsan leave out. The rates are therefore compared at a given pH,
  and the two solved pH values against a charge balance with and without it;
- **the pH root**: QSDsan finds [H+] to an absolute 1e-12 mol/L;
- **the 35 degC constants** (Ka, Henry): given to ``adm1`` at QSDsan's values,
  since the file has them rounded.

QSDsan's water vapour pressure, which also differs, enters only the gas outflow,
a reactor term there and so not compared.
"""

import dataclasses
import json
import math
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq

RECORD = json.loads((Path(__file__).parents[1] / "published" / "qsdsan.json").read_text())
SETS = ("usual", "moved")
RTOL = 1e-12

# --- asm1 -------------------------------------------------------------------

ASM1_SPECIES = {
    "S_I": "SI", "S_S": "SS", "X_I": "XI", "X_S": "XS", "X_BH": "XB_H", "X_BA": "XB_A",
    "X_P": "XP", "S_O": "SO", "S_NO": "SNO", "S_NH": "SNH", "S_ND": "SND", "X_ND": "XND",
    "S_ALK": "SALK",
}
ASM1_CONSTANTS = {
    "Y_A": "Y_A", "Y_H": "Y_H", "f_P": "f_P", "i_XB": "i_XB", "i_XP": "i_XP", "mu_H": "muH",
    "K_S": "KS", "K_O_H": "KOH", "K_NO": "KNO", "b_H": "bH", "eta_g": "etag", "eta_h": "etah",
    "k_h": "kh", "K_X": "KX", "mu_A": "muA", "K_NH": "KNH_A", "b_A": "bA", "K_O_A": "KOA",
    "k_a": "ka",
}
ASM1_PROCESSES = {
    "aero_growth_hetero": "aerobic_growth_heterotrophs",
    "anox_growth_hetero": "anoxic_growth_heterotrophs",
    "aero_growth_auto": "aerobic_growth_autotrophs",
    "decay_hetero": "decay_heterotrophs", "decay_auto": "decay_autotrophs",
    "ammonification": "ammonification", "hydrolysis": "hydrolysis_organics",
    "hydrolysis_N": "hydrolysis_organic_n",
}

# --- adm1 -------------------------------------------------------------------

_GROUPS = ("su", "aa", "fa", "c4", "pro", "ac", "h2")
ADM1_CONSTANTS = {
    "q_dis": "k_dis", "q_ch_hyd": "k_hyd_ch", "q_pr_hyd": "k_hyd_pr", "q_li_hyd": "k_hyd_li",
    "KS_IN": "K_S_IN", "KI_nh3": "K_I_nh3", "KI_h2_fa": "K_I_h2_fa", "KI_h2_c4": "K_I_h2_c4",
    "KI_h2_pro": "K_I_h2_pro", "kLa": "kLa",
    **{f"k_{g}": f"k_m_{g}" for g in _GROUPS}, **{f"K_{g}": f"K_S_{g}" for g in _GROUPS},
    **{f"b_{g}": f"k_dec_{g}" for g in _GROUPS}, **{f"Y_{g}": f"Y_{g}" for g in _GROUPS},
}
ADM1_PROCESSES = (
    "disintegration", "hydrolysis_carbohydrates", "hydrolysis_proteins", "hydrolysis_lipids",
    "uptake_sugars", "uptake_amino_acids", "uptake_lcfa", "uptake_valerate", "uptake_butyrate",
    "uptake_propionate", "uptake_acetate", "uptake_hydrogen",
    *(f"decay_X_{g}" for g in _GROUPS), "transfer_h2", "transfer_ch4", "transfer_co2",
)
#: The model's name for each organic component's carbon content.
ADM1_CARBON = {
    "S_su": "C_su", "S_aa": "C_aa", "S_fa": "C_fa", "S_va": "C_va", "S_bu": "C_bu",
    "S_pro": "C_pro", "S_ac": "C_ac", "S_ch4": "C_ch4", "S_I": "C_sI", "X_c": "C_xc",
    "X_ch": "C_ch", "X_pr": "C_pr", "X_li": "C_li", "X_I": "C_xI",
    **{f"X_{g}": "C_bac" for g in _GROUPS},
}
#: g COD per mole, as the published model has them.
ADM1_COD = {"S_va": 208.0, "S_bu": 160.0, "S_pro": 112.0, "S_ac": 64.0, "S_h2": 16.0, "S_ch4": 64.0}
GAS_CONSTANT = 0.083145  # bar m3/(kmol K), as in the BSM2 implementation


def _parameters(model, constants, names):
    p = np.array(model.default_parameters())
    for name, value in constants.items():
        if name.startswith("pH_limits_"):
            group = name.removeprefix("pH_limits_")
            p[model.param_index[f"pH_LL_{group}"]], p[model.param_index[f"pH_UL_{group}"]] = value
        else:
            p[model.param_index[names[name]]] = value
    return p


def _state(model, values):
    C = np.zeros(model.n_species)
    for species, value in values.items():
        C[model.species_index[species]] = value
    return jnp.asarray(C)


def _rates(model, C, p, conditions):
    fields = {name: jnp.asarray([value]) for name, value in conditions.items()}
    return dict(
        zip(model.reaction_names, np.asarray(model.rates(C, jnp.asarray(p), fields, 0)), strict=True)
    )


def _matrices(model, p, record, constants, processes, species):
    """The model's and the recorded matrix, on the recorded processes and the
    ``species`` given as ``{recorded name: model name}``."""
    ours = np.asarray(model.compute_stoich(jnp.asarray(p)))
    theirs = np.array(record["results"][constants]["matrix"])
    rows = [model.reaction_names.index(r) for r in processes]
    ours = ours[np.ix_(rows, [model.species_index[s] for s in species.values()])]
    theirs = theirs[np.ix_(range(len(rows)), [record["components"].index(s) for s in species])]
    names = list(species)
    return {s: ours[:, i] for i, s in enumerate(names)}, {s: theirs[:, i] for i, s in enumerate(names)}


@pytest.mark.verifies(
    "asm1",
    source="QSDsan 1.5.5 with EXPOsan 1.5.5's ASM1 process table",
    against="another_simulator",
    scope="full",
)
@pytest.mark.parametrize("constants", SETS)
def test_asm1_computes_qsdsans_rates(asm1, constants):
    record = RECORD["asm1"]
    assert list(ASM1_PROCESSES) == record["processes"]
    p = _parameters(asm1, record["constants"][constants], ASM1_CONSTANTS)
    ran = np.zeros(len(ASM1_PROCESSES), dtype=bool)
    for state, expected in zip(record["states"], record["results"][constants]["rates"], strict=True):
        # The record's alkalinity is g C/m3 of the published 12 g C/mol.
        C = {ASM1_SPECIES[s]: v / (12.0 if s == "S_ALK" else 1.0) for s, v in state.items()}
        rates = _rates(asm1, _state(asm1, C), p, {"T": 293.15})
        np.testing.assert_allclose([rates[r] for r in ASM1_PROCESSES.values()], expected, rtol=RTOL)
        ran |= np.array(expected) > 0
    assert ran.all()


@pytest.mark.parametrize("constants", SETS)
def test_asm1_has_qsdsans_matrix_apart_from_the_named_differences(asm1, constants):
    record = RECORD["asm1"]
    given = record["constants"][constants]
    p = _parameters(asm1, given, ASM1_CONSTANTS)
    ours, theirs = _matrices(
        asm1, p, record, constants, ASM1_PROCESSES.values(), ASM1_SPECIES
    )
    process = list(ASM1_PROCESSES).index
    # Oxygen equivalents: the printed 4.57 and 2.86 for the exact 32/7 and 20/7.
    theirs["S_O"][process("aero_growth_auto")] += (32 / 7 - 4.57) / given["Y_A"]
    theirs["S_NO"][process("anox_growth_hetero")] *= (20 / 7) / 2.86
    for species in set(ASM1_SPECIES) - {"S_ALK"}:
        np.testing.assert_allclose(ours[species], theirs[species], rtol=0, atol=RTOL * 20, err_msg=species)
    # Atomic weights: each closes the charge of ammonium and nitrate with its own.
    recorded = np.array(record["results"][constants]["matrix"])
    column = record["components"].index
    mass = record["molar_mass"]
    np.testing.assert_allclose(
        recorded[:, column("S_ALK")] / mass["S_ALK"],
        (recorded[:, column("S_NH")] - recorded[:, column("S_NO")]) / mass["S_NH"],
        rtol=0, atol=RTOL,
    )
    # 5e-9: the file writes ammonification's 1/14 to eight decimals.
    np.testing.assert_allclose(ours["S_ALK"], (ours["S_NH"] - ours["S_NO"]) / 14, rtol=0, atol=5e-9)


def _adm1_state(state):
    h2, ch4, co2 = state["gas"]
    return {
        **state["liquid"],
        "S_gas_h2": ADM1_COD["S_h2"] * h2, "S_gas_ch4": ADM1_COD["S_ch4"] * ch4, "S_gas_co2": co2,
    }


@pytest.mark.verifies(
    "adm1",
    source="QSDsan 1.5.5, ADM1",
    against="another_simulator",
    scope="partial: 35 degC only, and not the gas outflow",
)
@pytest.mark.parametrize("constants", SETS)
def test_adm1_computes_qsdsans_rates_at_a_given_ph(adm1, constants):
    record = RECORD["adm1"]
    mass, T = record["molar_mass"], record["T"]
    p = _parameters(adm1, record["constants"][constants], ADM1_CONSTANTS)

    def put(name, value):
        p[adm1.param_index[name]] = value

    # The 35 degC constants at QSDsan's values. Its Henry constants are per kg of
    # the measured element or COD, by the exact atomic weights.
    put("pKa_IN", -math.log10(record["Ka"][1]))
    put("pKa_co2", -math.log10(record["Ka"][2]))
    put("K_H_h2", record["henry"][0] / ADM1_COD["S_h2"])
    put("K_H_ch4", record["henry"][1] / ADM1_COD["S_ch4"])
    put("K_H_co2", record["henry"][2] / mass["S_IC"])
    put("R_T", GAS_CONSTANT * T)
    # Atomic weights: it converts the nitrogen half-saturation at 14 g/mol.
    put("K_S_IN", p[adm1.param_index["K_S_IN"]] * 14.0 / mass["S_IN"])
    at_given_ph = dataclasses.replace(adm1, derived_condition_fn=None, derived_fields=[])
    ran = np.zeros(len(ADM1_PROCESSES), dtype=bool)
    for state, expected in zip(record["states"], record["results"][constants]["rates"], strict=True):
        C = _state(adm1, _adm1_state(state))
        rates = _rates(at_given_ph, C, p, {"T": T, "pH": state["pH"]})
        expected = np.array(expected)
        expected[-1] /= mass["S_IC"]
        # The transfers are differences of nearly equal terms: 1e-11.
        np.testing.assert_allclose([rates[r] for r in ADM1_PROCESSES], expected, rtol=10 * RTOL)
        ran |= expected != 0
    assert ran.all()


@pytest.mark.parametrize("constants", SETS)
def test_adm1_has_qsdsans_matrix_apart_from_the_named_differences(adm1, constants):
    record = RECORD["adm1"]
    p = _parameters(adm1, record["constants"][constants], ADM1_CONSTANTS)
    species = {s: s for s in record["components"] if s != "H2O"}
    biological = ADM1_PROCESSES[:19]
    ours, theirs = _matrices(adm1, p, record, constants, biological, species)
    for s in set(species) - {"S_IC", "S_IN"}:
        np.testing.assert_allclose(ours[s], theirs[s], rtol=0, atol=RTOL, err_msg=s)
    # kmol N against kg N at the published 14 g/mol; the file writes the nitrogen
    # contents to eight decimals.
    np.testing.assert_allclose(ours["S_IN"], theirs["S_IN"] / 14, rtol=0, atol=2e-8)
    # Carbon contents: each closes the carbon of every process with its own, and
    # the two sets differ by less than 0.3 %.
    contents = {s: float(p[adm1.param_index[c]]) for s, c in ADM1_CARBON.items()}
    np.testing.assert_allclose(
        ours["S_IC"], -sum(ours[s] * c for s, c in contents.items()), rtol=0, atol=RTOL
    )
    np.testing.assert_allclose(
        theirs["S_IC"], -sum(theirs[s] * record["carbon"][s] for s in contents), rtol=0, atol=RTOL
    )
    for s, c in contents.items():
        assert 12 * c == pytest.approx(record["carbon"][s], rel=3e-3), s


def _solved_ph(state, Ka, carbonate, molar_mass):
    """The root of ADM1's charge balance at ``state``, with CO3 2- when
    ``carbonate`` (its second dissociation constant) is not zero."""
    c = state["liquid"]
    acids = {"S_ac": Ka[3], "S_pro": Ka[4], "S_bu": Ka[5], "S_va": Ka[6]}

    def charge(pH):
        h = 10.0**-pH
        inorganic = c["S_IC"] * Ka[2] * (h + 2 * carbonate) / (h * h + Ka[2] * h + Ka[2] * carbonate)
        return (
            c["S_cat"] - c["S_an"] + h - Ka[0] / h + c["S_IN"] * h / (h + Ka[1]) - inorganic
            - sum(c[s] / molar_mass[s] * k / (h + k) for s, k in acids.items())
        )

    return brentq(charge, 3.0, 12.0, xtol=1e-13)


def test_carbonate_is_the_whole_difference_between_the_solved_ph_values(adm1):
    record = RECORD["adm1"]
    T, Ka = record["T"], record["Ka"]
    second = 10.0**-10.33 * math.exp(14900 / 8.314462618 * (1 / 298.15 - 1 / T))
    shift = []
    for state, qsdsan in zip(record["states"], record["results"]["usual"]["pH"], strict=True):
        without = _solved_ph(state, Ka, 0.0, record["molar_mass"])
        # Its root is found to 1e-12 mol/L in [H+].
        assert qsdsan == pytest.approx(without, abs=1e-12 / 10.0**-without / math.log(10) + 1e-9)
        fields = adm1.default_conditions().with_(T=T).fields
        solved = adm1.derived_condition_fn(
            _state(adm1, _adm1_state(state)), adm1.default_parameters(), fields, 0
        )
        with_it = _solved_ph(state, Ka, second, ADM1_COD)
        # 2e-6: the last digit of the gas constant in the two sets of Ka.
        assert float(solved["pH"]) == pytest.approx(with_it, abs=2e-6)
        shift.append(with_it - without)
    # The sizes the model's page gives, at the default (digester) state and pH 8.5.
    assert shift[0] == pytest.approx(-0.004, abs=5e-4)
    assert shift[2] == pytest.approx(-0.036, abs=5e-4)
