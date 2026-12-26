"""Models exported to SumoSlang, checked by an independent reader of the files.

``tests/sumoslang_reader.py`` reads the workbooks from the published description
of the language and works out the rates, the stoichiometry and the tank's mass
balance from their text alone; they must equal aquakin's.
"""

from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.core.nodes import ParamNode
from aquakin.core.parser import parse_rate_expression
from aquakin.core.positivity import limited_rates
from aquakin.utils.sumo_model import sumo_model, write_sumo_model
from aquakin.utils.sumo_units import write_sumo_process_code
from aquakin.utils.sumoslang import SumoExportError, number_text, to_sumoslang
from tests.sumoslang_reader import Expression, Plant, read_xlsx, tables

MODELS = Path(aquakin.__file__).parent / "models"
SHIPPED = sorted(path.stem for path in MODELS.glob("*.yaml"))

# The shipped models whose rates read a quantity solved from the state.
REFUSED = {
    "adm1": "pH",
    "asm2d_chemp": "R_FeOH3, R_FePO4",
    "precipitation_metal_phosphate": "R_AlOH3, R_AlPO4, R_FeOH3, R_FePO4",
    "precipitation_metal_phosphate_bounded": "R_AlOH3, R_AlPO4, R_FeOH3, R_FePO4",
    "precipitation_metal_phosphate_equilibrium": "Xeq_AlOH3, Xeq_AlPO4, Xeq_FeOH3, Xeq_FePO4",
    "precipitation_struvite_calcite": "R_calcite, R_struvite",
    "wats_sewer": "pH",
}
EXPORTED = [name for name in SHIPPED if name not in REFUSED]
SECONDS = {"ozone_bromate", "uv_h2o2"}

# Conditions away from the reference temperature and from zero, so that every
# correction and switch is exercised.
CONDITIONS = {"T": 287.4, "pH": 7.3, "OH_scavenging": 3.0e4, "fluence_rate": 0.4}


def export(model, folder, **options):
    sheet = sumo_model(model, **options)
    write_sumo_process_code(sheet, folder, "exported")
    return sheet, Plant(folder, "exported test", {"Influent..Q": 0})


def states(model, count=6):
    """Random states over the model's own scales, some species nearly gone (so a
    positivity limiter acts), none exactly zero."""
    rng = np.random.default_rng(20261226)
    scale = np.asarray(model.default_concentrations(), dtype=float)
    scale = np.where(scale > 0, scale, np.median(scale[scale > 0]))
    spread = 10.0 ** rng.uniform(-1.0, 0.5, (count, scale.size))
    spread[count // 2 :] *= 10.0 ** rng.choice([0.0, -6.0], (count - count // 2, scale.size))
    return scale * spread


@pytest.mark.parametrize("name", EXPORTED)
def test_the_workbook_gives_the_models_rates_and_balance(name, tmp_path):
    model = aquakin.load_model(name)
    given = {c: v for c, v in CONDITIONS.items() if c in model.conditions_required}
    # A T no rate reads is not a condition of the export; every shipped one is.
    readable = {
        c: v for c, v in given.items() if f"cond_{c}" in {p.symbol for p in sumo_model(model).parameters}
    }
    rng = np.random.default_rng(7)
    params = model.default_parameters() * rng.uniform(0.9, 1.1, model.n_params)
    sheet, plant = export(model, tmp_path, params=params, conditions=readable)

    fields = {c: jnp.array([v]) for c, v in given.items()}
    stoich = np.asarray(model.compute_stoich(params))
    per_day = 86400.0 if name in SECONDS else 1.0
    symbols = [c.symbol for c in sheet.components]
    assert [symbol for _, symbol in plant.states] == symbols

    run = np.zeros(model.n_reactions, dtype=bool)
    for state in states(model):
        rates = limited_rates(model, model.rates(state, params, fields, 0), stoich, state)
        rates = per_day * np.asarray(rates)
        run |= rates != 0.0
        look = plant.values(state)
        found = [look("Tank", f"r{j + 1}") for j in range(model.n_reactions)]
        np.testing.assert_allclose(found, rates, rtol=1e-12)
        # At no flow the tank's balance is the reaction term alone. The error of
        # each sum is scaled by its terms, which can cancel.
        expected = per_day * np.asarray(model.dCdt(state, params, fields, 0))
        terms = np.abs(stoich.T) @ np.abs(rates)
        assert np.all(np.abs(np.array(plant.rhs(state)) - expected) <= 1e-12 * terms)

    assert run.all(), "every reaction ran in some state"

    written = [[look("Tank", f"v{j + 1}_{s}") for s in symbols] for j in range(model.n_reactions)]
    np.testing.assert_allclose(written, stoich, rtol=1e-12)


@pytest.mark.parametrize("name", EXPORTED)
def test_a_negative_state_gives_the_clipped_rates(name, tmp_path):
    """Every shipped model evaluates its rates with a negative concentration read
    as zero. Without that, a step just past zero can cross a Monod term's pole at
    minus its half-saturation, and the process runs backward without bound."""
    model = aquakin.load_model(name)
    _, plant = export(model, tmp_path)
    params, fields = model.default_parameters(), model.default_conditions().fields
    stoich = model.compute_stoich(params)
    per_day = 86400.0 if name in SECONDS else 1.0
    below = states(model, 1)[0]
    for i in range(model.n_species):
        state = below.copy()
        state[i] *= -0.01
        rates = limited_rates(model, model.rates(state, params, fields, 0), stoich, state)
        look = plant.values(state)
        found = [look("Tank", f"r{j + 1}") for j in range(model.n_reactions)]
        np.testing.assert_allclose(found, per_day * np.asarray(rates), rtol=1e-12)


def test_a_model_that_does_not_clip_is_exported_as_it_is(tmp_path):
    sheet = sumo_model(small_model(tmp_path))
    assert sheet.processes[0].rate == "k * A"
    assert not [v for v in sheet.variables if v.symbol.startswith("pos_")]


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_a_model_solved_from_the_state_is_refused(name):
    with pytest.raises(SumoExportError) as raised:
        sumo_model(aquakin.load_model(name))
    assert f"Cannot export '{name}' to SUMO: its rates read {REFUSED[name]}, " in str(raised.value)


@pytest.mark.parametrize(
    ("content", "biomass", "oxygen", "direction"),
    [(0.1, 200.0, 5e-4, 1.0), (0.35, 1e-3, 2.0, -1.0)],
    ids=["forward, little oxygen", "backward, little polyphosphate"],
)
def test_the_limiter_of_a_reversible_process_acts_in_both_directions(
    tmp_path, content, biomass, oxygen, direction
):
    """asm2d's phosphate storage runs backward just above its maximum content
    (0.34 g P/g COD); each way is throttled by what that way consumes."""
    model = aquakin.load_model("asm2d")
    _, plant = export(model, tmp_path)
    j = model.reaction_names.index("Aerobic_storage_of_XPP")
    params, fields = model.default_parameters(), model.default_conditions().fields
    state = np.array(model.default_concentrations(), dtype=float)
    for species, value in {"XPAO": biomass, "XPP": content * biomass, "SO2": oxygen}.items():
        state[model.species_index[species]] = value
    raw = model.rates(state, params, fields, 0)
    limited = float(limited_rates(model, raw, model.compute_stoich(params), state)[j])
    assert np.sign(limited) == direction
    assert abs(limited) < 0.6 * abs(float(raw[j]))
    assert plant.values(state)("Tank", f"r{j + 1}") == pytest.approx(limited, rel=1e-12, abs=0)


LIMITED = """
model: {{name: limited, version: '1', description: limited}}
positivity_limiter: {{threshold: 0.01, thresholds: {{B: 0.5}}, exclude: [C]}}
species:
  - {{name: A, units: g/m3, default_concentration: 1.0}}
  - {{name: B, units: g/m3, default_concentration: 1.0}}
  - {{name: C, units: g/m3, default_concentration: 1.0}}
conditions:
  - {{name: light, units: '-', default: 0.7}}
parameters:
  k: {{value: 0.5, units: 1/d}}
reactions:
  - {{name: R1, rate: '{rate}', stoichiometry: {{A: -1, B: -0.00005, C: -1}}}}
  - {{name: source, rate: 'k', stoichiometry: {{C: 1}}}}
"""


@pytest.mark.parametrize(
    ("rate", "one_way"),
    [
        ("k * [A] * {light}", True),
        ("k * exp(-[A])", True),
        ("k * max([A] - 2, 0)", True),
        ("k * (0.001 + [A]) ** ([B] - 1)", True),
        ("k * min([A], 0.4)", True),
        ("k * ([A] - 0.4)", False),
        ("-k * [B]", False),
    ],
)
def test_the_limiter_reads_each_species_own_threshold(tmp_path, rate, one_way):
    """A species of its own threshold, one excluded, a source with no reactant; a
    rate that cannot turn negative is written without the backward factors."""
    (tmp_path / "limited.yaml").write_text(LIMITED.format(rate=rate))
    model = aquakin.load_model_from_file(tmp_path / "limited.yaml")
    sheet, plant = export(model, tmp_path)
    assert ("lim_r1_rate" not in {v.symbol for v in sheet.variables}) == one_way
    params, fields = model.default_parameters(), model.default_conditions().fields
    for state in ([3.0, 0.2, 1e-4], [0.004, 0.45, 2.0], [0.3, 0.7, 0.0]):
        raw = model.rates(jnp.array(state), params, fields, 0)
        limited = limited_rates(model, raw, model.stoich_matrix, jnp.array(state))
        found = [plant.values(state)("Tank", f"r{j}") for j in (1, 2)]
        np.testing.assert_allclose(found, limited, rtol=1e-12)
        assert found[1] == 0.5


# --- expressions -----------------------------------------------------------------


NAMES = {"a": 1.7, "b": 0.4, "c": 3.2, "pH": 6.4, "T": 291.0}


@pytest.mark.parametrize(
    "text",
    [
        "a - (b - c)",
        "a - (b + c)",
        "a / (b / c)",
        "a / (b * c)",
        "a / b * c",
        "-(a + b) * c",
        "a - -b",
        "a + -b * c",
        "-a ** 2",
        "(-a) ** 2",
        "a ** b ** c",
        "(a ** b) ** c",
        "a ** -b",
        "2 / 7 * a",
        "1e-7 * a / 3e-9",
        "a * -0.5",
        "safe_div(a, b + c) * c",
        "monod(a, b) * monod_inh(a + b, c)",
        "monod_ratio(a, b, c) - monod_inh_ratio(a, b, c)",
        "max(a - b, c) - min(a - b, c)",
        "exp(-a) + log(c) + sqrt(a + b)",
        "pH_switch(a + 5) * c",
        "pH_inhibit(5, a + 5)",
        "pH_inhibit(a + 5, 5)",
        "arrhenius(a, 5000 * b)",
    ],
)
def test_an_expression_keeps_its_value(text):
    """The translation, read by SumoSlang's rules, has the tree's own value."""
    tree = parse_rate_expression(text)
    translated = Expression(to_sumoslang(tree, _symbol))
    assert translated(NAMES.__getitem__) == pytest.approx(_value(tree), rel=1e-12, abs=0)


def _symbol(leaf):
    return leaf.name if isinstance(leaf, ParamNode) else leaf.field_name


def _value(node):
    """The value of a tree by each node's own ``op``."""
    if hasattr(node, "value"):
        return node.value
    if isinstance(node, ParamNode):
        return NAMES[node.name]
    operands = [_value(child) for child in node.children()]
    return float(type(node).op((*operands, *(NAMES[c] for c in node.EXTRA_CONDITIONS))))


def test_celsius_arrhenius_reads_kelvin():
    from aquakin.core.nodes import ArrheniusCelsiusNode, ConstantNode

    node = ArrheniusCelsiusNode(ConstantNode(2.0), ConstantNode(5000.0))
    found = Expression(to_sumoslang(node, lambda leaf: "T"))(lambda name: 20.0)
    assert found == pytest.approx(2.0 * np.exp(-5000.0 / (8.314462618 * 293.15)), rel=1e-12)


def test_an_unknown_function_is_refused_by_name():
    from aquakin.core.nodes import RateFunction

    @dataclass(frozen=True)
    class Cube(RateFunction):
        x: ParamNode
        KIND = "cube"
        FUNCTION_NAME = "cube"

    with pytest.raises(SumoExportError, match=r"the function cube\(\) has no SumoSlang"):
        to_sumoslang(Cube(ParamNode("a")), _symbol)


def test_every_built_in_function_has_a_translation():
    from aquakin.core import nodes
    from aquakin.utils.sumoslang import _RULES

    built_in = {
        node
        for node in vars(nodes).values()
        if isinstance(node, type) and issubclass(node, nodes.RateFunction) and "KIND" in vars(node)
    }
    assert built_in - {nodes.RateFunction} == set(_RULES)


def test_numbers_have_a_point_and_no_exponent():
    values = [14, 1e-05, 2.5e20, -0.5]
    texts = ["14.0", "0.00001", "250000000000000000000.0", "-0.5"]
    assert [number_text(v) for v in values] == texts


# --- a model of one's own ----------------------------------------------------------


def small_model(tmp_path, parameters="k: {value: 0.5, units: 1/d}", species="A", extra="", **fields):
    rate = fields.get("rate", f"k * [{species}]")
    path = tmp_path / "small.yaml"
    path.write_text(
        f"model: {{name: small, version: '1', description: small}}\n{extra}\n"
        f"species:\n  - {{name: '{species}', units: g/m3, default_concentration: 1.0}}\n"
        f"parameters:\n  {parameters}\n"
        f"reactions:\n  - {{name: R1, rate: '{rate}', stoichiometry: {{'{species}': -1}}}}\n"
    )
    return aquakin.load_model_from_file(path)


def test_a_name_sumoslang_reads_as_something_else_is_respelled(tmp_path):
    sheet = sumo_model(small_model(tmp_path, "Q: {value: 0.5, units: 1/d}", rate="Q * [A]"))
    assert sheet.processes[0].rate == "aq_Q * A"
    assert "Names respelled as SumoSlang symbols: Q is aq_Q." in sheet.notes


def test_a_charge_is_spelled_out(tmp_path):
    sheet = sumo_model(small_model(tmp_path, species="BrO3-"))
    assert sheet.components[0].symbol == "BrO3m"
    assert sheet.processes[0].coefficients == {"BrO3m": -1.0}


def test_two_names_that_become_one_are_refused(tmp_path):
    model = small_model(tmp_path, "Br_m: {value: 0.5, units: 1/d}", "Br_-", rate="Br_m * [Br_-]")
    with pytest.raises(SumoExportError, match="'Br_m' and 'Br_-' are both 'Br_m'"):
        sumo_model(model)


def test_a_model_with_no_time_unit_is_refused(tmp_path):
    model = small_model(tmp_path, "k: {value: 0.5, units: '-'}")
    with pytest.raises(SumoExportError, match="name no single time unit"):
        sumo_model(model)


def test_the_stoichiometry_reads_the_constant_uncorrected_for_temperature(tmp_path):
    """A constant in both a rate and a coefficient: only the rate is corrected."""
    (tmp_path / "both.yaml").write_text(
        """
model: {name: both, version: '1', description: both}
species:
  - {name: A, units: g/m3, default_concentration: 2.0}
conditions:
  - {name: T, units: K, default: 283.15}
parameters:
  k: {value: 0.5, units: 1/d, temperature: {theta: 1.1, ref_T: 293.15}}
reactions:
  - {name: R1, rate: 'k * [A]', stoichiometry: {A: '-2 * k'}}
"""
    )
    model = aquakin.load_model_from_file(tmp_path / "both.yaml")
    _, plant = export(model, tmp_path)
    look = plant.values([2.0])
    assert look("Tank", "r1") == pytest.approx(0.5 * 1.1**-10 * 2.0, rel=1e-12)
    assert look("Tank", "v1_A") == -1.0


def test_a_condition_can_be_set_only_if_it_is_read(tmp_path):
    conditions = "conditions:\n  - {name: light, units: '-', default: 0.8}"
    model = small_model(tmp_path, rate="k * {light} * [A]", extra=conditions)
    for given, value in ((None, 0.8), ({"light": 0.3}, 0.3)):
        sheet = sumo_model(model, conditions=given)
        assert [p.value for p in sheet.parameters if p.symbol == "cond_light"] == [value]
    with pytest.raises(ValueError, match=r"conditions names dark, .* they read light"):
        sumo_model(model, conditions={"dark": 1.0})


@pytest.mark.parametrize("vector", ["params", "influent", "initial"])
def test_a_vector_of_the_wrong_length_is_refused(vector):
    with pytest.raises(ValueError, match=rf"{vector} has shape \(2,\); model 'asm1' takes"):
        sumo_model(aquakin.load_model("asm1"), **{vector: [1.0, 2.0]})


# --- the files ---------------------------------------------------------------------


def test_the_model_sheet_is_laid_out_as_documented(tmp_path):
    """Symbol row and column positions of the published figures: the matrix header
    on row 3 from column B, the components' columns in SUMO's order."""
    model = aquakin.load_model("asm1")
    sheet = write_sumo_model(model, tmp_path / "asm1 test.xlsx")
    book = read_xlsx(tmp_path / "asm1 test.xlsx")
    assert list(book) == ["Help", "Parameters", "Model", "Components", "Calculated variables"]
    matrix = book["Model"]
    assert [matrix[3, c] for c in range(2, 7)] == ["j", "Symbol", "Name", "SI", "SS"]
    assert [matrix[4, c] for c in (2, 3, 4, 6)] == [
        "1",
        "r1",
        "aerobic_growth_heterotrophs",
        "(-1.0) / Y_H",
    ]
    (components,) = tables(book["Components"])
    assert components.header == [
        *("Symbol", "Name", "Influent", "Initial concentration", "Primary effluent"),
        *("Activated sludge", "Digester", "Low limit", "High limit", "Unit", "Decimals"),
        *("Phase", "Particle size", "Handling", "SV group"),
    ]
    row = components.rows[4]
    assert (row["Symbol"], row["Phase"], row["Particle size"]) == ("XB_H", "L", "X")
    assert (row["Handling"], row["Unit"]) == ("Integrated", "g COD.m-3")
    groups = {t.tag: [r["Symbol"] for r in t.rows] for t in tables(book["Parameters"])}
    assert groups["Type(Stoichiometric)"] == ["Y_H", "Y_A", "i_XB", "i_XP", "f_P"]
    assert [row[1][:4] for row in sorted(book["Help"].items())][1:] == [n[:4] for n in sheet.notes]


@pytest.mark.parametrize("name", ["asm1.xlsm", "asm-1.xlsx", "1asm.xlsx"])
def test_a_file_name_sumo_does_not_accept_is_refused(tmp_path, name):
    with pytest.raises(ValueError, match="is not a name for a SUMO file"):
        write_sumo_model(aquakin.load_model("asm1"), tmp_path / name)


def test_the_aerated_component_must_exist(tmp_path):
    sheet = sumo_model(aquakin.load_model("asm1"))
    with pytest.raises(ValueError, match="no component 'O2'; it has SI, SS"):
        write_sumo_process_code(sheet, tmp_path, "asm1", oxygen="O2")
