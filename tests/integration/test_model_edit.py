"""Editing a model's reactions and parameters (``aquakin.plant.model_edit``) and
the worker commands behind the editor's model panel.

What a user types is checked against the model it belongs to, a whole set of
edits is loaded and compiled as the file it would be written as, and a save
writes the model and the flowsheet together: a project model in place, a
shipped model as a new project model that extends it.
"""

import hashlib
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

import aquakin
from aquakin.core.introspect import published_values
from aquakin.core.lexer import tokenize
from aquakin.core.parser import ParseError, parse_rate_expression
from aquakin.plant import Plant
from aquakin.plant.model_edit import (
    ModelEditError,
    SpeciesReferenceError,
    check_expression,
    check_model_edits,
    model_document,
    new_species,
    plan_model_save,
    save_model_edits,
    write_model_save,
)
from aquakin.plant.spec import SpecError, load_spec_file, write_spec
from aquakin.plant.species_references import drop_references, species_references
from tests.helpers import serve_lines, write_benchmark_values_as_own

BSM1 = Path(__file__).parents[2] / "aquakin" / "projects" / "bsm1" / "flowsheet.yaml"


@pytest.fixture
def decay_project(tmp_path, make_cstr_plant):
    """A project of the one-tank plant: ``flowsheet.yaml`` and the A -> B model
    copied into ``models/simple_decay.yaml`` (its rate ``k * [A]``, ``k`` a
    parameter of the reaction, 0.1)."""
    path = tmp_path / "decay" / "flowsheet.yaml"
    path.parent.mkdir()
    make_cstr_plant().to_spec(path)
    return path


@pytest.fixture
def bsm1_project(tmp_path):
    path = tmp_path / "bsm1" / "flowsheet.yaml"
    path.parent.mkdir()
    path.write_bytes(BSM1.read_bytes())
    return path


# ---------------------------------------------------------------------------
# Parse errors carry their position
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, position, message",
    [
        ("k * [A", 6, "Expected '\\]' at position 6"),
        ("k * * 2", 4, "Unexpected token '\\*' at position 4"),
        ("k $ 2", 2, "Unexpected character '\\$' at position 2"),
        ("k + 1..2", 4, "'1..2' at position 4 is not a number"),
        ("[ 1]", 2, "Expected species name after '\\['"),
        ("2 * foo([A])", 4, "Unknown function 'foo'"),
        ("1 + max(k)", 4, "max\\(\\) takes 2 or more"),
        ("k k", 2, "Unexpected token 'k' at position 2"),
    ],
)
def test_a_parse_error_carries_the_position_its_message_names(text, position, message):
    with pytest.raises(ParseError, match=message) as caught:
        parse_rate_expression(text)
    assert caught.value.position == position


def test_the_shared_tokenizer_locates_its_errors_for_any_language():
    with pytest.raises(KeyError) as caught:
        tokenize("a ? b", error=KeyError)
    assert caught.value.position == 2


# ---------------------------------------------------------------------------
# One expression
# ---------------------------------------------------------------------------


def test_a_valid_rate_lists_what_it_references():
    found = check_expression("muH * [SS] / (KS + [SS]) * {T} * rho_hetero_decay", model="asm1")
    assert found == {
        "ok": True,
        "error": None,
        "position": None,
        "references": {
            "species": ["SS"],
            "parameters": ["KS", "muH"],
            "conditions": ["T"],
            "expressions": ["rho_hetero_decay"],
        },
        "unknown": {"species": [], "parameters": [], "conditions": []},
    }


def test_a_syntax_error_is_reported_with_its_position():
    found = check_expression("muH * [SS] / (KS + [SS]", model="asm1")
    assert not found["ok"]
    assert found["position"] == 23
    assert "at position 23" in found["error"]


@pytest.mark.parametrize(
    "text, kind, error, position, unknown",
    [
        ("k_new * [SS]", "rate", "'k_new' is not a parameter or named expression of asm1", 0,
         {"species": [], "parameters": ["k_new"], "conditions": []}),
        ("bH * [SZ]", "rate", "'SZ' is not a species of asm1", 5,
         {"species": ["SZ"], "parameters": [], "conditions": []}),
        ("bH * {Temp}", "rate", "'Temp' is not a condition of asm1", 5,
         {"species": [], "parameters": [], "conditions": ["Temp"]}),
        ("-1 / Y_HH", "stoichiometry", "'Y_HH' is not a parameter of asm1", 5,
         {"species": [], "parameters": ["Y_HH"], "conditions": []}),
    ],
)
def test_a_name_the_model_does_not_define_is_reported_where_it_stands(
    text, kind, error, position, unknown
):
    found = check_expression(text, model="asm1", kind=kind)
    assert not found["ok"]
    assert found["error"].startswith(error)
    assert found["position"] == position
    assert found["unknown"] == unknown


def test_a_parameter_the_edit_adds_is_known():
    assert check_expression("k_new * [SS]", model="asm1", parameters=["k_new"])["ok"]


def test_a_reaction_may_use_its_own_local_parameters_only(decay_project):
    path = decay_project.parent / "models" / "simple_decay.yaml"
    model = "simple_decay"
    assert check_expression("2 * k * [A]", model=model, path=path, reaction="A_to_B")["ok"]
    elsewhere = check_expression("2 * k * [A]", model=model, path=path)
    assert elsewhere["unknown"]["parameters"] == ["k"]


@pytest.mark.parametrize("text", ["-1.5", "auto", "?", "1e-3", "-(1 - Y_H) / Y_H"])
def test_a_coefficient_may_be_a_number_auto_or_an_expression_in_parameters(text):
    assert check_expression(text, model="asm1", kind="stoichiometry")["ok"]


@pytest.mark.parametrize(
    "text, error",
    [
        ("[SS] / Y_H", "uses an unsupported expression element \\(SpeciesNode\\)"),
        ("rho_hetero_decay", "'rho_hetero_decay' is a named expression"),
        ("", "write a coefficient"),
    ],
)
def test_a_coefficient_may_not_use_the_state_or_named_expressions(text, error):
    found = check_expression(text, model="asm1", kind="stoichiometry")
    assert not found["ok"]
    assert re.search(error, found["error"])


def test_an_empty_rate_and_an_unknown_kind_are_refused():
    assert check_expression("  ", model="asm1")["error"] == "write an expression"
    with pytest.raises(
        ValueError, match="kind must be one of \\['rate', 'stoichiometry', 'composition'\\]"
    ):
        check_expression("k", model="asm1", kind="speciation")


def test_conditions_a_model_derives_are_known():
    """A speciation block makes pH a condition rates may use."""
    assert "pH" in model_document("adm1")["conditions"]
    assert check_expression("k_dis * [X_c] * {pH}", model="adm1")["references"]["conditions"] == [
        "pH"
    ]


# ---------------------------------------------------------------------------
# Reading a model
# ---------------------------------------------------------------------------


def test_the_document_holds_each_reaction_and_parameter_as_text():
    doc = model_document("asm1")
    assert (doc["source"], doc["path"], doc["sha256"], doc["extends"]) == (
        "shipped",
        None,
        None,
        None,
    )
    decay = next(r for r in doc["reactions"] if r["name"] == "decay_heterotrophs")
    assert decay["rate"] == "rho_hetero_decay"
    assert decay["stoichiometry"][:2] == [
        {"species": "XB_H", "value": "-1.0"},
        {"species": "XS", "value": "1 - f_P"},
    ]
    muH = next(p for p in doc["parameters"] if p["name"] == "muH")
    assert muH == {"name": "muH", "reaction": None, "value": "6.0", "units": "1/d",
                   "description": ""}
    assert doc["species"][:2] == ["SI", "SS"]


def test_a_project_model_is_described_with_its_file_and_base(bsm1_project, decay_project):
    path = decay_project.parent / "models" / "simple_decay.yaml"
    doc = model_document("simple_decay", path)
    assert doc["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert doc["parameters"] == [
        {"name": "k", "reaction": "A_to_B", "value": "0.1", "units": "s-1", "description": ""}
    ]
    bsm2 = Path(__file__).parents[2] / "aquakin" / "projects" / "bsm2" / "models"
    derived = model_document("asm1_bsm2", bsm2 / "asm1_bsm2.yaml")
    assert derived["extends"] == "asm1"
    assert len(derived["reactions"]) == 8  # the base's, merged in


def test_the_document_holds_the_model_as_a_petersen_matrix(decay_project):
    doc = model_document("simple_decay", decay_project.parent / "models" / "simple_decay.yaml")
    assert doc["matrix"] == {
        "species": [{"name": "A", "units": "mol/L"}, {"name": "B", "units": "mol/L"}],
        "reactions": [
            {
                "name": "A_to_B",
                "rate": "k * [A]",
                "cells": [{"text": "-1", "value": "-1"}, {"text": "1", "value": "1"}],
            }
        ],
    }
    # A parameter-dependent coefficient keeps its text and gets its number; a
    # species the reaction does not name is blank in both.
    growth = model_document("asm1")["matrix"]["reactions"][0]
    assert growth["name"] == "aerobic_growth_heterotrophs"
    assert growth["cells"][:2] == [{"text": "", "value": ""}, {"text": "-1 / Y_H", "value": "-1.493"}]


def test_a_model_that_is_not_there_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="Built-in model 'asm9' not found"):
        model_document("asm9")
    with pytest.raises(SpecError, match=r"model file .*none\.yaml does not exist"):
        model_document("x", tmp_path / "none.yaml")


# ---------------------------------------------------------------------------
# A set of edits
# ---------------------------------------------------------------------------


def test_valid_edits_pass():
    edits = {
        "reactions": {"decay_heterotrophs": {"rate": "2 * bH * [XB_H]",
                                             "stoichiometry": {"XP": "f_P * 1.0"}}},
        "parameters": {"bH": {"value": "0.5", "units": "1/d", "description": "decay"}},
    }
    assert check_model_edits("asm1", None, edits) == {"ok": True, "errors": []}


@pytest.mark.parametrize(
    "edits, field, message, position",
    [
        ({"reactions": {"decay_heterotrophs": {"rate": "bH * ([XB_H]"}}},
         "reactions.decay_heterotrophs.rate", "Expected '\\)'", 12),
        ({"reactions": {"decay_heterotrophs": {"rate": "bH2 * [XB_H]"}}},
         "reactions.decay_heterotrophs.rate", "'bH2' is not a parameter .* Did you mean: bH", 0),
        ({"reactions": {"decay_heterotrophs": {"stoichiometry": {"XP": "[XP]"}}}},
         "reactions.decay_heterotrophs.stoichiometry.XP", "unsupported expression element", None),
        ({"reactions": {"decay": {"rate": "bH"}}},
         "reactions.decay", "asm1 has no reaction 'decay'", None),
        ({"reactions": {"decay_heterotrophs": {"parameters": {"k": {"value": "1"}}}}},
         "reactions.decay_heterotrophs.parameters.k", "has no local parameter 'k'", None),
        ({"reactions": {"decay_heterotrophs": {"reference": "x"}}},
         "reactions.decay_heterotrophs", "'reference' is not a field an edit may set", None),
        ({"parameters": {"bH": {"value": "fast"}}},
         "parameters.bH.value", "'fast' is not a number", None),
        ({"parameters": {"bH": {"value": "nan"}}},
         "parameters.bH.value", "'nan' is not a number", None),
        ({"parameters": {"bH": {"bounds": [0, 1]}}},
         "parameters.bH", "'bounds' is not a field an edit may set", None),
        ({"parameters": {"bH": {"value": "100"}}},
         "parameters.bH", "parameter value 100.0 is outside bounds", None),
        ({"parameters": {"k new": {"value": "1"}}},
         "parameters.k new", "'k new' cannot be a parameter's name", None),
        ({"parameters": {"k_new": {"units": "1/d"}}},
         "parameters.k_new.value", "a new parameter needs a value", None),
        ({"conditions": {"T": {}}}, "conditions",
         "only reactions, species and parameters can be edited", None),
        ({"parameters": {"rho_hetero_decay": {"value": "1"}}},
         "model", "Names appear in both model parameters and expressions", None),
    ],
)
def test_each_problem_with_an_edit_is_reported_by_field(edits, field, message, position):
    found = check_model_edits("asm1", None, edits)
    assert not found["ok"]
    (error,) = [e for e in found["errors"] if e["field"] == field]
    assert re.search(message, error["error"]), error
    assert error["position"] == position


def test_a_compile_error_is_reported_against_the_model():
    """A coefficient the parser takes but the compiler refuses (``auto`` with
    nothing to solve it from) is the model's error."""
    found = check_model_edits(
        "asm1", None, {"reactions": {"decay_heterotrophs": {"stoichiometry": {"XP": "auto"}}}}
    )
    assert found["errors"] == [{
        "field": "model",
        "error": "reaction 'decay_heterotrophs' has an 'auto' stoichiometric coefficient "
        "(['XP']) but declares no quantities to conserve it from: add a per-reaction "
        "`conserved_for: [COD, ...]` or a model-level `conserved_for:`.",
        "position": None,
    }]


def test_a_reaction_the_schema_refuses_is_named_by_its_name_not_its_index():
    zero = dict.fromkeys(["XB_A", "XS", "XP", "XND"], "0")
    found = check_model_edits("asm1", None, {"reactions": {"decay_autotrophs": {"stoichiometry": zero}}})
    assert found["errors"] == [{
        "field": "reactions.decay_autotrophs",
        "error": "Reaction 'decay_autotrophs' has all-zero stoichiometric coefficients; this "
        "reaction would contribute nothing to dC/dt.",
        "position": None,
    }]


@pytest.mark.parametrize(
    "text, message",
    [("- a\n", "Top-level YAML in x must be a mapping, got list"),
     ("a: [\n", "Failed to parse YAML from x")],
)
def test_resolving_a_model_that_is_not_a_mapping_is_refused(text, message):
    from aquakin.schema.loader import resolve_model_data

    with pytest.raises(ValueError, match=re.escape(message)):
        resolve_model_data(text, "x")


def test_a_new_parameter_used_by_an_edited_rate_makes_a_valid_model():
    edits = {
        "reactions": {"decay_heterotrophs": {"rate": "k_new * [XB_H]"}},
        "parameters": {"k_new": {"value": "0.3", "units": "1/d"}},
    }
    assert check_model_edits("asm1", None, edits)["ok"]


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------


def test_a_shipped_model_is_saved_as_a_project_model_that_extends_it(bsm1_project):
    spec = load_spec_file(bsm1_project)
    before = bsm1_project.read_bytes()
    edits = {
        "reactions": {"decay_heterotrophs": {"rate": "2 * bH * [XB_H]"}},
        "parameters": {"bA": {"value": "0.06"}, "k2": {"value": "1.5", "units": "1/d"}},
    }
    planned = save_model_edits(
        spec, bsm1_project, model="asm1", edits=edits, name="asm1_bsm1", dry_run=True
    )
    target = bsm1_project.parent / "models" / "asm1_bsm1.yaml"
    units = [u for u, e in spec["units"].items() if e.get("model") == "asm1"]
    assert planned == {"model": "asm1_bsm1", "model_file": str(target), "units": units,
                       "warning": None, "references": [], "spec": None}
    assert not target.exists() and bsm1_project.read_bytes() == before

    saved = save_model_edits(spec, bsm1_project, model="asm1", edits=edits, name="asm1_bsm1")
    assert yaml.safe_load(target.read_text()) == {
        "model": {"name": "asm1_bsm1", "extends": "asm1"},
        "parameters": {"bA": {"value": 0.06}, "k2": {"value": 1.5, "units": "1/d"}},
        "reactions": [{"name": "decay_heterotrophs", "rate": "2 * bH * [XB_H]"}],
    }
    written = load_spec_file(bsm1_project)
    assert written == saved["spec"]
    assert list(written["models"]) == ["asm1_bsm1"]
    assert written["models"]["asm1_bsm1"]["source"] == "models/asm1_bsm1.yaml"
    assert all(written["units"][u]["model"] == "asm1_bsm1" for u in units)
    assert len(units) == 10
    # The project loads asm1 with the benchmark's set, which gives bA a value.
    assert written["models"]["asm1_bsm1"]["parameters"] == {"bA": 0.06}

    edited = aquakin.load_model_from_file(target)
    assert float(edited.default_parameters()[edited.param_index["k2"]]) == 1.5
    i = edited.reaction_names.index("decay_heterotrophs")
    assert edited.rate_asts[i].param_names() == {"bH"}
    assert float(edited.default_parameters()[edited.param_index["bA"]]) == 0.06


def test_a_reagent_written_in_the_shipped_model_switches_too():
    from aquakin.plant.model_edit import _switched

    spec = {
        "models": {"asm1": {"source": "shipped"}, "adm1": {"source": "shipped"}},
        "units": {
            "dose": {"kind": "dosing", "model": "adm1", "reagent": {"model": "asm1"}},
            "dig": {"kind": "digester", "model": "adm1"},
        },
    }
    out, used = _switched(spec, "asm1", "asm1_x")
    assert used == ["dose"]
    assert out["units"]["dose"]["reagent"]["model"] == "asm1_x"
    assert out["units"]["dose"]["model"] == "adm1"
    assert list(out["models"]) == ["adm1"]


def test_a_project_model_is_edited_in_place_and_a_solve_follows_it(decay_project):
    """Doubling the one rate of the A -> B model doubles its rate constant: the
    tank's steady state ``A* = (Q/V) / (Q/V + k)`` goes from 0.1/0.2 to 0.1/0.3."""
    model_file = decay_project.parent / "models" / "simple_decay.yaml"
    spec = load_spec_file(decay_project)
    digest = hashlib.sha256(model_file.read_bytes()).hexdigest()
    edits = {"reactions": {"A_to_B": {"rate": "2 * k * [A]",
                                      "parameters": {"k": {"description": "first order"}}}}}
    out = save_model_edits(spec, decay_project, model="simple_decay", edits=edits, sha256=digest)
    assert out["model"] == "simple_decay" and out["units"] == ["feed", "tank"]
    assert out["warning"] is None  # a file without comments loses nothing
    data = yaml.safe_load(model_file.read_text())
    (reaction,) = data["reactions"]
    assert reaction["rate"] == "2 * k * [A]"
    assert reaction["stoichiometry"] == {"A": -1, "B": 1}  # kept as it was
    assert reaction["parameters"]["k"] == {
        "value": 0.1, "units": "s-1", "bounds": [1.0e-3, 10.0], "description": "first order"
    }
    # The flowsheet records the edited model's content: it reads back without a warning.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plant = Plant.from_spec(decay_project)
    steady = plant.steady_state()
    np.testing.assert_allclose(float(steady.state[0]), 0.1 / 0.3, rtol=1e-8)


def test_an_extends_file_gets_only_the_changed_fields_as_overrides(tmp_path):
    (tmp_path / "models").mkdir()
    model_file = tmp_path / "models" / "asm1_x.yaml"
    model_file.write_text(
        "model: {name: asm1_x, extends: asm1}\nparameters:\n  muH: {value: 4.0}\n"
    )
    spec = {"format": 2, "name": "x", "models": {"asm1_x": {"source": "models/asm1_x.yaml"}},
            "units": {}, "connections": []}
    flowsheet = tmp_path / "flowsheet.yaml"
    save_model_edits(
        spec, flowsheet, model="asm1_x",
        edits={"parameters": {"muH": {"units": "1/day"}, "KS": {"value": "15"}},
               "reactions": {"decay_heterotrophs": {"stoichiometry": {"XP": "0.1"}}}},
    )
    assert yaml.safe_load(model_file.read_text()) == {
        "model": {"name": "asm1_x", "extends": "asm1"},
        "parameters": {"muH": {"value": 4.0, "units": "1/day"}, "KS": {"value": 15.0}},
        "reactions": [{"name": "decay_heterotrophs", "stoichiometry": {"XP": 0.1}}],
    }
    model = aquakin.load_model_from_file(model_file)
    i, j = model.reaction_names.index("decay_heterotrophs"), model.species_index["XS"]
    # The override kept the rest of the base reaction's stoichiometry.
    assert np.asarray(model.compute_stoich(model.default_parameters()))[i, j] == pytest.approx(
        1 - 0.08, rel=1e-12
    )
    assert load_spec_file(flowsheet)["models"]["asm1_x"]["source"] == "models/asm1_x.yaml"


@pytest.mark.parametrize(
    "name, existing, message",
    [
        ("asm3", None, "'asm3' is the name of a shipped model"),
        ("bad name", None, "model name 'bad name' must start with a letter"),
        (None, None, "give the model made from the shipped 'asm1' a name"),
        ("asm1_bsm1", "other: 1\n", "models/asm1_bsm1.yaml already exists with different"),
    ],
)
def test_a_name_that_clashes_is_refused_and_nothing_is_written(
    bsm1_project, name, existing, message
):
    target = bsm1_project.parent / "models" / "asm1_bsm1.yaml"
    if existing is not None:
        target.parent.mkdir()
        target.write_text(existing)
    before = bsm1_project.read_bytes()
    with pytest.raises(SpecError, match=message):
        save_model_edits(
            load_spec_file(bsm1_project), bsm1_project, model="asm1",
            edits={"parameters": {"bA": {"value": "0.06"}}}, name=name,
        )
    assert bsm1_project.read_bytes() == before
    assert (target.read_text() if target.exists() else None) == existing


def test_a_name_the_flowsheet_already_gives_another_model_is_refused(bsm1_project):
    spec = load_spec_file(bsm1_project)
    spec["models"]["mine"] = {"source": "elsewhere/mine.yaml"}
    with pytest.raises(SpecError, match="already has a model named 'mine'"):
        save_model_edits(
            spec, bsm1_project, model="asm1", name="mine",
            edits={"parameters": {"bA": {"value": "0.06"}}}, dry_run=True,
        )


def test_saving_the_same_edit_again_under_the_same_name_is_allowed(bsm1_project):
    """The file already holds exactly what would be written: no clash."""
    edits = {"parameters": {"bA": {"value": "0.06"}}}
    spec = load_spec_file(bsm1_project)
    save_model_edits(spec, bsm1_project, model="asm1", edits=edits, name="asm1_bsm1")
    again = save_model_edits(
        spec, bsm1_project, model="asm1", edits=edits, name="asm1_bsm1", dry_run=True
    )
    assert again["model"] == "asm1_bsm1"


def test_an_invalid_edit_writes_nothing(bsm1_project):
    before = bsm1_project.read_bytes()
    with pytest.raises(ModelEditError, match=re.escape("reactions.decay_heterotrophs.rate: 'bH2'")) as caught:
        save_model_edits(
            load_spec_file(bsm1_project), bsm1_project, model="asm1", name="asm1_bsm1",
            edits={"reactions": {"decay_heterotrophs": {"rate": "bH2 * [XB_H]"}}},
        )
    assert caught.value.errors[0]["field"] == "reactions.decay_heterotrophs.rate"
    assert bsm1_project.read_bytes() == before
    assert not (bsm1_project.parent / "models").exists()


def test_a_project_model_changed_on_disk_or_outside_the_project_is_refused(
    decay_project, tmp_path_factory
):
    spec = load_spec_file(decay_project)
    edits = {"reactions": {"A_to_B": {"rate": "2 * k * [A]"}}}
    with pytest.raises(SpecError, match="has changed on disk since it was opened for editing"):
        save_model_edits(spec, decay_project, model="simple_decay", edits=edits, sha256="0" * 64)
    # As the message says: open the model again, and its edits save.
    path = decay_project.parent / "models" / "simple_decay.yaml"
    again = model_document("simple_decay", path)["sha256"]
    save_model_edits(spec, decay_project, model="simple_decay", edits=edits, sha256=again)
    assert yaml.safe_load(path.read_text())["reactions"][0]["rate"] == "2 * k * [A]"

    outside = tmp_path_factory.mktemp("elsewhere") / "simple_decay.yaml"
    outside.write_bytes(path.read_bytes())
    path.unlink()
    spec = load_spec_file(decay_project)
    spec["models"]["simple_decay"] = {"source": str(outside)}
    edits = {"reactions": {"A_to_B": {"rate": "3 * k * [A]"}}}
    with pytest.raises(SpecError, match="outside the flowsheet's folder; save the flowsheet"):
        save_model_edits(spec, decay_project, model="simple_decay", edits=edits)
    # As the message says: saving the flowsheet copies the model in, then it saves.
    written = write_spec(spec, decay_project)
    save_model_edits(written, decay_project, model="simple_decay", edits=edits)
    assert yaml.safe_load(path.read_text())["reactions"][0]["rate"] == "3 * k * [A]"
    assert yaml.safe_load(outside.read_text())["reactions"][0]["rate"] == "2 * k * [A]"


def test_a_flowsheet_that_cannot_be_written_puts_the_model_file_back(decay_project, bsm1_project):
    model_file = decay_project.parent / "models" / "simple_decay.yaml"
    before = model_file.read_bytes()
    spec = load_spec_file(decay_project)
    spec["units"]["tank"]["volume"] = "large"
    with pytest.raises(SpecError, match=r"units\.tank"):
        save_model_edits(
            spec, decay_project, model="simple_decay",
            edits={"reactions": {"A_to_B": {"rate": "2 * k * [A]"}}},
        )
    assert model_file.read_bytes() == before
    spec = load_spec_file(bsm1_project)
    spec["units"]["tank1"]["volume"] = "large"
    with pytest.raises(SpecError, match=r"units\.tank1"):
        save_model_edits(
            spec, bsm1_project, model="asm1", name="asm1_bsm1",
            edits={"parameters": {"bA": {"value": "0.06"}}},
        )
    assert not (bsm1_project.parent / "models" / "asm1_bsm1.yaml").exists()


# ---------------------------------------------------------------------------
# Through the worker
# ---------------------------------------------------------------------------


def test_the_worker_answers_the_model_panel_commands(bsm1_project):
    edits = {"reactions": {"decay_heterotrophs": {"rate": "2 * bH * [XB_H]"}}}
    doc, expr, checked, planned, refused = serve_lines(
        {"id": 1, "command": "model_document", "name": "asm1"},
        {"id": 2, "command": "check_expression", "expression": "bH * [XB_H",
         "model": "asm1", "reaction": "decay_heterotrophs"},
        {"id": 3, "command": "check_model_edits", "model": "asm1", "edits": edits},
        {"id": 4, "command": "save_model_edits", "spec": load_spec_file(bsm1_project),
         "path": str(bsm1_project), "model": "asm1", "edits": edits, "name": "asm1_bsm1",
         "dry_run": True},
        {"id": 5, "command": "save_model_edits", "spec": load_spec_file(bsm1_project),
         "path": str(bsm1_project), "model": "asm1", "edits": edits, "name": "asm3"},
    )
    assert doc["ok"] and doc["result"]["name"] == "asm1"
    assert expr["result"]["position"] == 10 and not expr["result"]["ok"]
    assert checked["result"] == {"ok": True, "errors": []}
    assert planned["result"]["model_file"] == str(bsm1_project.parent / "models" / "asm1_bsm1.yaml")
    assert refused == {"id": 5, "ok": False, "type": "SpecError",
                       "error": "'asm3' is the name of a shipped model; choose another name"}


@pytest.mark.parametrize(
    "text, found",
    [
        ("a: 1\n", False),
        ("# heading\na: 1\n", True),
        ("a: 1  # trailing\n", True),
        ("a: 'x # y'\nb: \"x # y\"\n", False),
        ("a: x#y\nk#: 1\n", False),
        ("a: |\n  x # y\n", False),
    ],
)
def test_a_comment_is_found_where_yaml_reads_one(text, found):
    from aquakin.plant.model_edit import has_comments

    assert has_comments(text) is found


def test_rewriting_a_commented_project_model_warns_that_its_comments_go(decay_project):
    model_file = decay_project.parent / "models" / "simple_decay.yaml"
    model_file.write_text("# The A -> B model.\n" + model_file.read_text())
    planned = save_model_edits(
        load_spec_file(decay_project), decay_project, model="simple_decay",
        edits={"reactions": {"A_to_B": {"rate": "2 * k * [A]"}}}, dry_run=True,
    )
    assert planned["warning"] == (
        "Comments in models/simple_decay.yaml will not be kept when it is saved."
    )


# ---------------------------------------------------------------------------
# Adding and removing reactions and coefficients
# ---------------------------------------------------------------------------

#: An edit set of every kind the matrix makes, on asm1: a coefficient added
#: (SO to hydrolysis_organics) and one removed (XND from hydrolysis_organic_n), a
#: new reaction using a new parameter, and a reaction removed.
MATRIX_EDITS = {
    "reactions": {
        "hydrolysis_organics": {"stoichiometry": {"SO": "-0.1"}},
        "hydrolysis_organic_n": {"stoichiometry": {"XND": None}},
        "ammonia_stripping": {
            "new": True, "rate": "k_strip * [SNH]", "description": "stripped to air",
            "stoichiometry": {"SNH": "-1", "SALK": None},
        },
    },
    "parameters": {"k_strip": {"value": "2.5", "units": "1/d"}},
    "remove": {"reactions": ["decay_autotrophs"]},
}


def test_matrix_edits_of_a_shipped_model_are_written_through_extends_and_remove(bsm1_project):
    """A reaction of the base is removed by the new file's ``remove:`` block, and
    a coefficient of the base by writing it as ``null`` (an override's
    stoichiometry merges onto the base's key by key, so leaving it out would
    keep it)."""
    saved = save_model_edits(
        load_spec_file(bsm1_project), bsm1_project, model="asm1", edits=MATRIX_EDITS,
        name="asm1_strip",
    )
    target = Path(saved["model_file"])
    assert yaml.safe_load(target.read_text()) == {
        "model": {"name": "asm1_strip", "extends": "asm1"},
        "parameters": {"k_strip": {"value": 2.5, "units": "1/d"}},
        "reactions": [
            {"name": "hydrolysis_organics", "stoichiometry": {"SO": -0.1}},
            {"name": "hydrolysis_organic_n", "stoichiometry": {"XND": None}},
            {"name": "ammonia_stripping", "rate": "k_strip * [SNH]",
             "description": "stripped to air", "stoichiometry": {"SNH": -1.0}},
        ],
        "remove": {"reactions": ["decay_autotrophs"]},
    }
    base = aquakin.load_model("asm1")
    edited = aquakin.load_model_from_file(target)
    assert edited.reaction_names == [
        r for r in base.reaction_names if r != "decay_autotrophs"
    ] + ["ammonia_stripping"]
    stoich = np.asarray(edited.compute_stoich(edited.default_parameters()))
    base_stoich = np.asarray(base.compute_stoich(base.default_parameters()))

    def row(model, values, reaction):
        return dict(zip(model.species, values[model.reaction_names.index(reaction)], strict=True))

    hydrolysis = row(edited, stoich, "hydrolysis_organics")
    assert hydrolysis["SO"] == -0.1
    assert hydrolysis == {**row(base, base_stoich, "hydrolysis_organics"), "SO": -0.1}
    n_hydrolysis = row(edited, stoich, "hydrolysis_organic_n")
    assert n_hydrolysis == {**row(base, base_stoich, "hydrolysis_organic_n"), "XND": 0.0}
    assert row(base, base_stoich, "hydrolysis_organic_n")["XND"] == -1.0  # it was there
    stripping = row(edited, stoich, "ammonia_stripping")
    assert stripping == {**dict.fromkeys(edited.species, 0.0), "SNH": -1.0}
    i = edited.reaction_names.index("ammonia_stripping")
    assert edited.rate_asts[i].param_names() == {"k_strip"}


def test_a_plain_project_file_adds_and_drops_its_own_entries(decay_project):
    """Without ``extends:`` a removed coefficient or reaction is simply left out
    of the file: no zero, no ``remove:`` block (which needs a base)."""
    model_file = decay_project.parent / "models" / "simple_decay.yaml"
    spec = load_spec_file(decay_project)
    save_model_edits(spec, decay_project, model="simple_decay", edits={
        "reactions": {
            "A_to_B": {"stoichiometry": {"A": None}},
            "B_to_A": {"new": True, "rate": "k2 * [B]", "stoichiometry": {"A": "1", "B": "-1"}},
        },
        "parameters": {"k2": {"value": "0.05", "units": "s-1"}},
    })
    data = yaml.safe_load(model_file.read_text())
    assert "remove" not in data
    assert [r["name"] for r in data["reactions"]] == ["A_to_B", "B_to_A"]
    assert data["reactions"][0]["stoichiometry"] == {"B": 1}
    assert data["reactions"][1] == {"name": "B_to_A", "rate": "k2 * [B]",
                                    "stoichiometry": {"A": 1.0, "B": -1.0}}
    model = aquakin.load_model_from_file(model_file)
    np.testing.assert_array_equal(
        np.asarray(model.compute_stoich(model.default_parameters())), [[0.0, 1.0], [1.0, -1.0]]
    )

    spec = load_spec_file(decay_project)
    save_model_edits(spec, decay_project, model="simple_decay",
                     edits={"remove": {"reactions": ["B_to_A"]}})
    data = yaml.safe_load(model_file.read_text())
    assert [r["name"] for r in data["reactions"]] == ["A_to_B"] and "remove" not in data


def test_an_extends_file_drops_its_override_of_a_reaction_it_removes(tmp_path):
    """An override of a base reaction goes with the reaction (listed in
    ``remove:``); a coefficient the file itself added is left out, one the base
    holds is written as ``null``, and an override left with nothing in it goes."""
    (tmp_path / "models").mkdir()
    model_file = tmp_path / "models" / "asm1_x.yaml"
    model_file.write_text(
        "model: {name: asm1_x, extends: asm1}\n"
        "reactions:\n"
        "- {name: decay_heterotrophs, rate: 2 * rho_hetero_decay}\n"
        "- {name: hydrolysis_organics, stoichiometry: {SO: -0.1}}\n"
        "- {name: ammonification, stoichiometry: {SO: -0.2}}\n"
        "remove: {reactions: [decay_autotrophs]}\n"
    )
    spec = {"format": 2, "name": "x", "models": {"asm1_x": {"source": "models/asm1_x.yaml"}},
            "units": {}, "connections": []}
    save_model_edits(spec, tmp_path / "flowsheet.yaml", model="asm1_x", edits={
        "reactions": {
            "hydrolysis_organics": {"stoichiometry": {"SO": None}},
            "ammonification": {"stoichiometry": {"SO": None, "SND": None}},
        },
        "remove": {"reactions": ["decay_heterotrophs"]},
    })
    assert yaml.safe_load(model_file.read_text()) == {
        "model": {"name": "asm1_x", "extends": "asm1"},
        "reactions": [{"name": "ammonification", "stoichiometry": {"SND": None}}],
        "remove": {"reactions": ["decay_autotrophs", "decay_heterotrophs"]},
    }


@pytest.mark.parametrize(
    "edits, field, message",
    [
        ({"reactions": {"x": {"new": True, "rate": "kh", "stoichiometry": {"SS": "1"}},
                        "": {"new": True, "rate": "kh", "stoichiometry": {"SS": "1"}}}},
         "reactions..name", "name the new reaction"),
        ({"reactions": {"1x": {"new": True, "rate": "kh", "stoichiometry": {"SS": "1"}}}},
         "reactions.1x.name", "'1x' cannot be a reaction's name: use letters, digits and _"),
        ({"reactions": {"ammonification": {"new": True, "rate": "kh",
                                           "stoichiometry": {"SS": "1"}}}},
         "reactions.ammonification.name", "asm1 already has a reaction 'ammonification'"),
        ({"reactions": {"decay_autotrophs": {"new": True, "rate": "bA",
                                             "stoichiometry": {"SS": "1"}}},
          "remove": {"reactions": ["decay_autotrophs"]}},
         "reactions.decay_autotrophs.name", "asm1 already has a reaction 'decay_autotrophs'"),
        ({"reactions": {"x": {"new": True, "rate": "kh", "stoichiometry": {"SS": None}}}},
         "reactions.x.stoichiometry", "give the new reaction at least one coefficient"),
        ({"reactions": {"x": {"new": True, "rate": "kh", "stoichiometry": {"SS": "1"},
                              "parameters": {"k": {"value": "1"}}}}},
         "reactions.x.parameters", "a new reaction has no parameters of its own"),
        ({"reactions": {"x": {"new": True, "stoichiometry": {"SS": "1"}}}},
         "reactions.x.rate", "write an expression"),
        ({"reactions": {"ammonification": {"stoichiometry": {"SQ": "1"}}}},
         "reactions.ammonification.stoichiometry.SQ", "'SQ' is not a species of asm1"),
        ({"remove": {"reactions": ["decay"]}},
         "reactions.decay", "asm1 has no reaction 'decay'"),
        ({"remove": {"expressions": ["rho_hetero_decay"]}}, "remove.expressions",
         "only reactions and species can be removed here"),
        ({"reactions": {"decay_autotrophs": {"rate": "bA * [XB_A]"}},
          "remove": {"reactions": ["decay_autotrophs"]}},
         "reactions.decay_autotrophs", "'decay_autotrophs' is removed by these edits"),
    ],
)
def test_each_problem_with_a_reaction_edit_is_reported_by_field(edits, field, message):
    found = check_model_edits("asm1", None, edits)
    assert not found["ok"]
    (error,) = [e for e in found["errors"] if e["field"] == field]
    assert error["error"].startswith(message), error


def test_a_new_reaction_may_take_the_name_of_one_the_file_removes(tmp_path):
    """A model's ``remove:`` block applies to its base before the file merges
    onto it, so a new reaction under a removed reaction's name replaces it."""
    model_file = tmp_path / "asm1_x.yaml"
    model_file.write_text(
        "model: {name: asm1_x, extends: asm1}\nremove: {reactions: [decay_autotrophs]}\n"
    )
    new = {"new": True, "rate": "bA * [XB_A]", "stoichiometry": {"XB_A": "-1", "XI": "1"}}
    edits = {"reactions": {"decay_autotrophs": new}}
    assert check_model_edits("asm1_x", model_file, edits)["ok"]
    spec = {"format": 2, "name": "x", "models": {"asm1_x": {"source": "asm1_x.yaml"}},
            "units": {}, "connections": []}
    save_model_edits(spec, tmp_path / "flowsheet.yaml", model="asm1_x", edits=edits)
    model = aquakin.load_model_from_file(model_file)
    assert model.reaction_names[-1] == "decay_autotrophs"
    row = np.asarray(model.compute_stoich(model.default_parameters()))[-1]
    assert dict(zip(model.species, row, strict=True)) == {
        **dict.fromkeys(model.species, 0.0), "XB_A": -1.0, "XI": 1.0
    }


# ---------------------------------------------------------------------------
# Adding and removing species
# ---------------------------------------------------------------------------

SPO4 = {"new": True, "units": "g_P/m3", "phase": "soluble", "default_concentration": "2",
        "description": "phosphate", "composition": {"P": "1"}}
UPTAKE = {"new": True, "rate": "kh * [SPO4]", "stoichiometry": {"SPO4": "-1", "XI": "0.5"}}
#: XND out of asm1: the reaction and the named expression only it used go too.
NO_XND = {"remove": {"species": ["XND"], "reactions": ["hydrolysis_organic_n"]}}


def test_the_document_gives_each_species_and_the_composition_s_elements(decay_project):
    doc = model_document("asm1")
    assert doc["elements"] == ["COD", "N"]
    assert doc["phases"] == ["soluble", "particulate", "gas"]
    assert doc["species_details"][doc["species"].index("SNO")] == {
        "name": "SNO", "description": "Nitrate + nitrite nitrogen", "units": "g_N/m3",
        "phase": "soluble", "default_concentration": "5.0",
        "composition": {"COD": "-32/7", "N": "1.0"},
    }
    plain = model_document("simple_decay", decay_project.parent / "models" / "simple_decay.yaml")
    assert plain["elements"] is None
    assert plain["species_details"][1] == {  # no phase declared: read from the name
        "name": "B", "description": "Product", "units": "mol/L", "phase": "soluble",
        "default_concentration": "0.0", "composition": {},
    }


def test_an_expression_may_use_a_species_the_edit_adds_and_not_one_it_removes():
    assert check_expression("kh * [SPO4]", model="asm1", species=["SPO4"])["ok"]
    gone = check_expression("kh * [XND]", model="asm1", removed_species=["XND"])
    assert gone["error"].startswith("'XND' is not a species of asm1") and gone["position"] == 5


def test_a_species_added_to_a_shipped_model_is_written_and_used(bsm1_project):
    """A new species is appended with every field given, and a new reaction may
    use it; the saved model has it, with its composition."""
    edits = {"species": {"SPO4": SPO4}, "reactions": {"p_uptake": UPTAKE}}
    assert check_model_edits("asm1", None, edits) == {"ok": True, "errors": []}
    saved = save_model_edits(load_spec_file(bsm1_project), bsm1_project, model="asm1",
                             edits=edits, name="asm1_p")
    data = yaml.safe_load(Path(saved["model_file"]).read_text())
    assert data["species"] == [{"name": "SPO4", "description": "phosphate", "units": "g_P/m3",
                                "phase": "soluble", "default_concentration": 2.0,
                                "composition": {"P": 1.0}}]
    model = aquakin.load_model_from_file(saved["model_file"])
    assert model.species == [*aquakin.load_model("asm1").species, "SPO4"]
    assert float(model.default_concentrations()[model.species_index["SPO4"]]) == 2.0
    row = np.asarray(model.compute_stoich(model.default_parameters()))[-1]
    assert dict(zip(model.species, row, strict=True)) == {
        **dict.fromkeys(model.species, 0.0), "SPO4": -1.0, "XI": 0.5
    }
    assert saved["references"] == []  # BSM1 has no translator to warn about


def test_a_species_removed_from_a_shipped_model_takes_its_unused_expression(bsm1_project):
    """XND goes through ``remove:``, and with it the named expression only the
    removed reaction used; every other coefficient of asm1 stays."""
    saved = save_model_edits(load_spec_file(bsm1_project), bsm1_project, model="asm1",
                             edits=NO_XND, name="asm1_x")
    data = yaml.safe_load(Path(saved["model_file"]).read_text())
    assert data == {"model": {"name": "asm1_x", "extends": "asm1"},
                    "remove": {"reactions": ["hydrolysis_organic_n"], "species": ["XND"],
                               "expressions": ["rho_hydrolysis_n"]}}
    model = aquakin.load_model_from_file(saved["model_file"])
    base = aquakin.load_model("asm1")
    assert model.species == [s for s in base.species if s != "XND"]
    stoich = np.asarray(model.compute_stoich(model.default_parameters()))
    base_stoich = np.asarray(base.compute_stoich(base.default_parameters()))
    for i, reaction in enumerate(model.reaction_names):
        expected = dict(zip(base.species, base_stoich[base.reaction_names.index(reaction)],
                            strict=True))
        expected.pop("XND")
        assert dict(zip(model.species, stoich[i], strict=True)) == expected
    written = load_spec_file(bsm1_project)
    assert "XND" not in written["units"]["influent"]["composition"]
    assert "XND" not in written["units"]["clarifier"]["particulate_species"]
    assert {r["action"] for r in saved["references"]} == {"drop"}


#: XP out of asm1, what it held in decay left in XI.
NO_XP = {"remove": {"species": ["XP"]},
         "reactions": {r: {"stoichiometry": {"XI": "f_P"}}
                       for r in ("decay_heterotrophs", "decay_autotrophs")}}


def _saved_twice(path, first, second):
    """``(file, model)`` of asm1 with the edits of two saves, one after the other."""
    saved = save_model_edits(load_spec_file(path), path, model="asm1", edits=first, name="mine")
    save_model_edits(saved["spec"], path, model="mine", edits=second)
    return (yaml.safe_load(Path(saved["model_file"]).read_text()),
            aquakin.load_model_from_file(saved["model_file"]))


def _coefficients(model, species):
    """The reactions that change ``species``, each with its coefficient."""
    column = np.asarray(model.compute_stoich(model.default_parameters()))[:, model.species_index[species]]
    return {r: float(c) for r, c in zip(model.reaction_names, column, strict=True) if c != 0.0}


def test_a_species_added_back_has_only_the_coefficients_it_is_given(bsm1_project):
    """The base's own for that name were removed with it: asm1's f_P in both
    decay reactions made 1.08 g COD of each g decayed."""
    again = {"new": True, "units": "g_COD/m3", "phase": "particulate",
             "default_concentration": "0", "composition": {"COD": "1"}}
    data, model = _saved_twice(bsm1_project, NO_XP, {"species": {"XP": again}})
    assert _coefficients(model, "XP") == {}
    assert data["remove"]["species"] == ["XP"]
    assert {r["name"]: r["stoichiometry"] for r in data["reactions"]} == {
        r: {"XI": "f_P", "XP": None} for r in ("decay_heterotrophs", "decay_autotrophs")}


def test_a_species_added_back_keeps_a_coefficient_typed_for_it(bsm1_project):
    """In another unit than the base's, whose coefficients would be far off."""
    base = aquakin.load_model("asm1")
    assert len(_coefficients(base, "SALK")) > 2
    again = {"new": True, "units": "g/m3", "phase": "soluble", "default_concentration": "350",
             "composition": {}}
    given = {"ammonification": {"stoichiometry": {"SALK": "3.57"}}}
    _, model = _saved_twice(
        bsm1_project, {"remove": {"species": ["SALK"]}},
        {"species": {"SALK": again}, "reactions": given})
    assert _coefficients(model, "SALK") == {"ammonification": 3.57}
    # Taken out once more, none of its coefficients is left in the file.
    file = bsm1_project.parent / "models" / "mine.yaml"
    save_model_edits(load_spec_file(bsm1_project), bsm1_project, model="mine",
                     edits={"remove": {"species": ["SALK"]}})
    data = yaml.safe_load(file.read_text())
    assert "reactions" not in data and data["remove"] == {"species": ["SALK"]}
    assert "SALK" not in aquakin.load_model_from_file(file).species


def test_a_plain_project_file_drops_a_removed_species_and_its_coefficients(decay_project):
    model_file = decay_project.parent / "models" / "simple_decay.yaml"
    """Its own entries go, with its named expressions that only the removed
    reaction used (the ``expressions:`` block with them, once empty)."""
    model_file.write_text(model_file.read_text().replace(
        "      B: +1", "      B: +1\n  - name: B_away\n    rate: r_b\n"
        "    stoichiometry: {B: 1}\n").replace(
            "reactions:", "parameters:\n  k2: {value: 0.2}\nexpressions:\n  r_b: k2 * [B]\n"
            "reactions:"))
    edits = {"remove": {"species": ["B"], "reactions": ["B_away"]}}
    spec = load_spec_file(decay_project)
    save_model_edits(spec, decay_project, model="simple_decay", edits=edits)
    data = yaml.safe_load(model_file.read_text())
    assert [s["name"] for s in data["species"]] == ["A"] and "remove" not in data
    assert "expressions" not in data
    assert [r["name"] for r in data["reactions"]] == ["A_to_B"]
    assert data["reactions"][0]["stoichiometry"] == {"A": -1}
    model = aquakin.load_model_from_file(model_file)
    assert model.species == ["A"]


CHAIN = """model: {name: chain}
species: [{name: A, default_concentration: 1.0}, {name: B}, {name: C}]
parameters: {k: {value: 0.1}}
expressions: {r_a: "k * [A]", r_b: "k * [B]"}
reactions:
  - {name: A_to_B, rate: r_a, stoichiometry: {A: -1, B: 1}}
  - {name: A_to_C, rate: "r_a", stoichiometry: {A: -1, C: 1}}
  - {name: B_away, rate: r_b, stoichiometry: {B: -1}}
"""


def test_an_expression_two_rates_still_use_stays(tmp_path):
    (tmp_path / "models").mkdir()
    model_file = tmp_path / "models" / "chain.yaml"
    model_file.write_text(CHAIN)
    spec = {"format": 2, "name": "x", "models": {"chain": {"source": "models/chain.yaml"}},
            "units": {}, "connections": []}
    edits = {"remove": {"species": ["B"], "reactions": ["B_away"]}}
    save_model_edits(spec, tmp_path / "flowsheet.yaml", model="chain", edits=edits)
    data = yaml.safe_load(model_file.read_text())
    assert data["expressions"] == {"r_a": "k * [A]"}
    assert [r["stoichiometry"] for r in data["reactions"]] == [{"A": -1}, {"A": -1, "C": 1}]


def test_a_removed_species_left_in_an_override_s_coefficients_leaves_the_file(tmp_path):
    """An extends file's own override that names the species loses that
    coefficient, and is dropped when nothing is left in it."""
    (tmp_path / "models").mkdir()
    model_file = tmp_path / "models" / "asm1_x.yaml"
    model_file.write_text(
        "model: {name: asm1_x, extends: asm1}\n"
        "reactions:\n- {name: hydrolysis_organic_n, stoichiometry: {XND: -0.9}}\n"
        "- {name: decay_autotrophs, stoichiometry: {XND: 0.1, XP: 0.05}}\n"
    )
    spec = {"format": 2, "name": "x", "models": {"asm1_x": {"source": "models/asm1_x.yaml"}},
            "units": {}, "connections": []}
    save_model_edits(spec, tmp_path / "flowsheet.yaml", model="asm1_x", edits=NO_XND)
    assert yaml.safe_load(model_file.read_text()) == {
        "model": {"name": "asm1_x", "extends": "asm1"},
        "reactions": [{"name": "decay_autotrophs", "stoichiometry": {"XP": 0.05}}],
        "remove": {"reactions": ["hydrolysis_organic_n"], "species": ["XND"],
                   "expressions": ["rho_hydrolysis_n"]},
    }


def _species(**fields):
    return {"species": {"SPO4": {**SPO4, **fields}}}


@pytest.mark.parametrize(
    "edits, field, message",
    [
        ({"species": {"SS": {"units": "g/m3"}}}, "species.SS", "only a new species can be given"),
        ({"species": {"": SPO4}}, "species..name", "name the new species"),
        ({"species": {"1P": SPO4}}, "species.1P.name", "'1P' cannot be a species' name"),
        ({"species": {"SNH": SPO4}}, "species.SNH.name", "asm1 already has a species 'SNH'"),
        (_species(colour="blue"), "species.SPO4", "'colour' is not a field an edit may set"),
        (_species(units=" "), "species.SPO4.units", "give the new species its units"),
        (_species(phase="liquid"), "species.SPO4.phase",
         "choose its phase: soluble, particulate, gas"),
        (_species(default_concentration="-1"), "species.SPO4.default_concentration",
         "a concentration cannot be negative"),
        (_species(default_concentration="lots"), "species.SPO4.default_concentration",
         "'lots' is not a number"),
        ({"species": {"SPO4": {k: v for k, v in SPO4.items() if k != "composition"}}},
         "species.SPO4.composition",
         "asm1 declares a composition on every species: give the new species its contents"),
        (_species(composition={"P": "i_XB * ("}), "species.SPO4.composition.P", "Expected"),
        (_species(composition={"P": "[SS]"}), "species.SPO4.composition.P",
         "A species' content uses an unsupported expression element"),
        (_species(composition={"P": " "}), "species.SPO4.composition.P", "write a content"),
        (_species(composition={"P": "auto"}), "species.SPO4.composition.P",
         "'auto' is not a content: write a number or an expression of parameters"),
        ({"remove": {"species": ["SP"]}}, "species.SP", "asm1 has no species 'SP'"),
        ({"remove": {"species": ["XND"], "reactions": ["hydrolysis_organic_n"]},
          "reactions": {"decay_autotrophs": {"stoichiometry": {"XND": "0.1"}}}},
         "reactions.decay_autotrophs.stoichiometry.XND", "'XND' is removed by these edits"),
        ({"remove": {"species": ["XND"]}}, "expressions.rho_hydrolysis_n",
         "named expression 'rho_hydrolysis_n' uses XND, which these edits remove, and a rate "
         "still uses it"),
        ({"remove": {"species": ["XND"]},
          "reactions": {"hydrolysis_organic_n": {"rate": "kh * [XND]"}}},
         "reactions.hydrolysis_organic_n.rate", "'XND' is not a species of asm1"),
        ({**NO_XND, "reactions": {"x": {**UPTAKE, "rate": "kh * ("}}},
         "reactions.x.rate", "Expected a number, a name"),
    ],
)
def test_each_problem_with_a_species_edit_is_reported_by_field(edits, field, message):
    found = check_model_edits("asm1", None, edits)
    assert not found["ok"]
    matching = [e for e in found["errors"] if e["field"] == field]
    assert matching, found["errors"]
    assert matching[0]["error"].startswith(message), matching[0]


@pytest.mark.parametrize(
    "name, phase, units",
    [
        # ASM1's soluble species: three in g_N/m3, two in g_COD/m3, one each in g_O2 and mol.
        ("SPO4", "soluble", "g_N/m3"),
        # Its particulates: five in g_COD/m3, XND in g_N/m3.
        ("XPAO", "particulate", "g_COD/m3"),
        # It has no gas, so nothing to take units from.
        ("S_gas_CH4", "gas", ""),
    ],
)
def test_a_new_species_takes_the_phase_its_name_gives_and_that_phase_s_usual_units(
    name, phase, units
):
    assert new_species("asm1", None, f" {name} ") == {
        "ok": True,
        "error": "",
        "species": {"name": name, "description": "", "units": units, "phase": phase,
                    "default_concentration": "0", "composition": {"COD": "", "N": ""}},
    }


def test_a_new_species_name_the_model_cannot_take_is_refused_by_the_worker(decay_project):
    model_file = decay_project.parent / "models" / "simple_decay.yaml"
    taken, digit, filled = serve_lines(
        {"id": 1, "command": "new_species", "model": "asm1", "name": "SO"},
        {"id": 2, "command": "new_species", "model": "asm1", "name": "1x"},
        {"id": 3, "command": "new_species", "model": "simple_decay", "path": str(model_file),
         "name": "C"},
    )
    assert taken["result"]["error"] == "asm1 already has a species 'SO'"
    assert not taken["result"]["ok"]
    assert digit["result"]["error"].startswith("'1x' cannot be a species' name")
    # A model without composition: its new species takes none; its units are mol/L.
    assert filled["result"] == {"ok": True, "error": "", "species": {
        "name": "C", "description": "", "units": "mol/L", "phase": "soluble",
        "default_concentration": "0", "composition": None}}


def test_a_model_without_composition_refuses_one_on_a_new_species(decay_project):
    model_file = decay_project.parent / "models" / "simple_decay.yaml"
    new = {"new": True, "units": "mol/L", "phase": "soluble"}
    assert check_model_edits("simple_decay", model_file, {"species": {"C": new}})["ok"]
    found = check_model_edits("simple_decay", model_file,
                              {"species": {"C": {**new, "composition": {"N": "1"}}}})
    assert found["errors"] == [{"field": "species.C.composition", "position": None,
                                "error": "simple_decay declares no composition, so its species "
                                "take none"}]


def test_a_removed_species_named_by_a_rate_of_a_reaction_also_removed_is_no_problem():
    """SND's one rate goes with ammonification; what is left uses it nowhere.
    XB_A's go with the autotrophs' reactions, but the model's populations still
    name it, which the model reports."""
    edits = {"remove": {"species": ["SND"], "reactions": ["ammonification"]}}
    assert check_model_edits("asm1", None, edits) == {"ok": True, "errors": []}
    autotroph = ["aerobic_growth_autotrophs", "decay_autotrophs"]
    found = check_model_edits("asm1", None, {"remove": {"species": ["XB_A"], "reactions": autotroph}})
    assert found["errors"] == [{"field": "model", "position": None, "error": "Population 'A' "
                                "biomass names undeclared species 'XB_A'. Did you mean: XB_H?"}]


def test_a_rate_that_names_a_removed_species_is_reported_where_it_stands(decay_project):
    model_file = decay_project.parent / "models" / "simple_decay.yaml"
    found = check_model_edits("simple_decay", model_file, {"remove": {"species": ["A"]}})
    assert found["errors"][0] == {
        "field": "reactions.A_to_B.rate", "position": None,
        "error": "the rate of 'A_to_B' uses 'A', which these edits remove",
    }


# -- where a flowsheet names a species ----------------------------------------


def _report_spec(tmp_path):
    """A flowsheet (as plain data) naming asm1's SNH in every way one can."""
    (tmp_path / "feed.csv").write_text("t,Q,SS,SNH [g/m3]\n0,1,1,1\n")
    return {
        "units": {
            "feed": {"kind": "influent", "model": "asm1",
                     "composition": {"SS": 1.0, "SNH": 2.0}, "units": {"SNH": "mg/L"}},
            "table": {"kind": "influent", "model": "asm1", "series": "feed.csv"},
            "tank": {"kind": "cstr", "model": "asm1",
                     "aeration": {"mode": "kla", "kla": 1.0, "species": "SNH",
                                  "stripped": {"SNH": 0.5, "SS": 0.1}}},
            "tank2": {"kind": "cstr", "model": "asm1",
                      "aeration": {"mode": "kla", "kla": 1.0, "stripped": [["SNH", 0.5, 1.0]]}},
            "clar": {"kind": "ideal_clarifier", "model": "asm1",
                     "particulate_species": ["XS", "SNH"]},
            "only": {"kind": "ideal_clarifier", "model": "asm1", "particulate_species": ["SNH"]},
            "dose": {"kind": "dosing", "sensor": "tank", "measured_species": "SNH",
                     "reagent": {"model": "asm1", "composition": {"SNH": 1.0, "SS": 2.0}}},
            "probe": {"kind": "sensor", "model": "asm1", "measured": "SNH"},
            "pi": {"kind": "pi_controller", "model": "asm1", "measured_species": "SNH"},
            "probe2": {"kind": "sensor", "model": "asm1", "measured": "N = [SNH] + [SNO]"},
            "law": {"kind": "expression_controller", "model": "asm1",
                    "law": "k * ([SNH] - 1)", "constants": {"k": 2.0}},
            "other": {"kind": "cstr", "model": "asm2d"},
            "adm": {"kind": "cstr", "model": "adm1"},
        },
        "connections": [
            {"from": "feed.out", "to": "tank.inlet",
             "seed": {"concentrations": {"SNH": 1.0, "SS": 2.0}}},
            "tank.out -> other.inlet",
            {"from": "tank.out", "to": "adm.inlet", "translator": {"kind": "asm1_to_adm1"}},
            {"from": "adm.out", "to": "tank2.inlet", "translator": {"kind": "adm1_to_asm1"}},
            "tank2.out -> clar.inlet",
        ],
    }


def test_every_place_a_flowsheet_names_a_removed_species_is_reported(tmp_path):
    spec = _report_spec(tmp_path)
    found = species_references(spec, "asm1", removed=["SNH"], added=["SPO4"],
                               compiled=aquakin.load_model("asm1"), base_dir=tmp_path)
    assert [(r["action"], r["path"], r["message"]) for r in found] == [
        ("drop", ["units", "feed", "composition"], "feed: its composition for SNH is dropped"),
        ("drop", ["units", "feed", "units"], "feed: its units for SNH is dropped"),
        ("block", ["units", "table", "series"],
         "table: its table feed.csv has a column for SNH; remove the column"),
        ("block", ["units", "tank", "aeration", "species"], "tank: its aeration aerates SNH"),
        ("drop", ["units", "tank", "aeration", "stripped"],
         "tank: SNH is no longer stripped by its aeration"),
        ("drop", ["units", "tank2", "aeration", "stripped"],
         "tank2: SNH is no longer stripped by its aeration"),
        ("drop", ["units", "clar", "particulate_species"],
         "clar: SNH is dropped from its particulate species"),
        ("block", ["units", "only", "particulate_species"],
         "only: SNH is its only entry of particulate species; choose another"),
        ("drop", ["units", "dose", "reagent", "composition"],
         "dose: its reagent's content of SNH is dropped"),
        ("block", ["units", "dose", "measured_species"], "dose: its measured species is SNH"),
        ("block", ["units", "probe", "measured"], "probe: it senses SNH"),
        ("block", ["units", "pi", "measured_species"], "pi: its measured species is SNH"),
        ("block", ["units", "probe2", "measured"], "probe2: it senses SNH"),
        ("block", ["units", "law", "law"], "law: its control law reads [SNH]"),
        ("drop", ["connections", 0, "seed", "concentrations"],
         "feed.out -> tank.inlet: its seed concentration of SNH is dropped"),
        ("block", ["connections", 1], "tank.out -> other.inlet joins asm1 and asm2d with no "
         "translator, and asm1 would no longer have the same species"),
        ("block", ["connections", 1], "tank.out -> other.inlet joins asm1 and asm2d with no "
         "translator, and asm1 would no longer have the same species"),
        ("block", ["connections", 2, "translator"], "tank.out -> adm.inlet: its translator maps SNH"),
        ("block", ["connections", 3, "translator"], "adm.out -> tank2.inlet: its translator maps SNH"),
        ("warn", ["connections", 3, "translator"],
         "adm.out -> tank2.inlet: its translator gives SPO4 nothing, so it arrives at zero"),
    ]
    assert species_references(spec, "asm2d", removed=["SNH"], base_dir=tmp_path) == [
        r for r in species_references(spec, "asm2d", removed=["SNH"], base_dir=tmp_path)
        if r["path"][:2] == ["connections", 1]
    ]


def test_dropping_takes_out_each_dropped_value_and_leaves_the_rest(tmp_path):
    spec = _report_spec(tmp_path)
    found = species_references(spec, "asm1", removed=["SNH"], base_dir=tmp_path)
    out = drop_references(spec, found)
    units = out["units"]
    assert units["feed"]["composition"] == {"SS": 1.0} and units["feed"]["units"] == {}
    assert units["tank"]["aeration"]["stripped"] == {"SS": 0.1}
    assert units["tank"]["aeration"]["species"] == "SNH"  # a block is left for the user
    assert units["tank2"]["aeration"]["stripped"] == []
    assert units["clar"]["particulate_species"] == ["XS"]
    assert units["only"]["particulate_species"] == ["SNH"]
    assert units["dose"]["reagent"]["composition"] == {"SS": 2.0}
    assert out["connections"][0]["seed"]["concentrations"] == {"SS": 2.0}
    assert spec["units"]["feed"]["composition"] == {"SS": 1.0, "SNH": 2.0}  # not changed


def test_an_added_particulate_joins_the_solids_of_the_units_on_the_model():
    """A list left out starts from its setting's default; one left empty, or a
    membrane's left out (every particulate of its model), needs nothing."""
    spec = {
        "units": {
            "given": {"kind": "ideal_clarifier", "model": "asm1", "particulate_species": ["XS"]},
            "unset": {"kind": "primary_clarifier", "model": "asm1"},
            "none": {"kind": "ideal_clarifier", "model": "asm1", "particulate_species": []},
            "membrane": {"kind": "mbr", "model": "asm1"},
            "other": {"kind": "ideal_clarifier", "model": "asm3"},
            "layered": {"kind": "clarifier", "model": "asm1", "particulate_species": ["XS"]},
        }
    }
    found = species_references(spec, "asm1", added=["XMIC", "SPO4"], added_solids={"XMIC": 0.75})
    assert [(r["action"], r["path"], r["message"]) for r in found] == [
        ("add", ["units", "given", "particulate_species"],
         "given: XMIC is added to its particulate species"),
        ("add", ["units", "unset", "settling_species"],
         "unset: XMIC is added to its settling species"),
        ("add", ["units", "layered", "particulate_species"],
         "layered: XMIC is added to its particulate species, with a TSS factor of 0.75"),
    ]
    out = drop_references(spec, found)["units"]
    assert out["given"]["particulate_species"] == ["XS", "XMIC"]
    assert out["unset"]["settling_species"] == ["XS", "XI", "XB_H", "XB_A", "XP", "XND", "XMIC"]
    assert all(out[u] == spec["units"][u] for u in ("none", "membrane", "other"))
    # The factors left out start from the setting's default too.
    assert out["layered"]["tss_factors"] == {
        "XS": 0.75, "XI": 0.75, "XB_H": 0.75, "XB_A": 0.75, "XP": 0.75, "XND": 0.0, "XMIC": 0.75}
    assert "tss_factors" not in out["given"]
    assert spec["units"]["given"]["particulate_species"] == ["XS"]  # not changed
    [unknown] = [r for r in species_references(
        spec, "asm1", added=["XMIC"], added_solids={"XMIC": None}) if "layered" in r["path"]]
    assert "it counts 1 g of solids per unit until you give its TSS factor" in unknown["message"]
    assert "tss_factors" not in drop_references(spec, [unknown])["units"]["layered"]


def test_a_saved_model_s_new_particulate_is_settled_by_the_plant_it_is_saved_with(bsm1_project):
    """By the phase the edit gives it, not by its name; through a model that
    extends the edited one as well."""
    spec = load_spec_file(bsm1_project)
    solid = {**SPO4, "phase": "particulate"}
    biomass = {**solid, "units": "g_COD/m3", "composition": {"COD": 1.0}}
    edits = {"species": {"XDIS": SPO4, "PART": solid, "XMIC": biomass}}
    saved = save_model_edits(spec, bsm1_project, model="asm1", edits=edits, name="mine")
    assert saved["spec"]["units"]["clarifier"]["particulate_species"][-3:] == [
        "XND", "PART", "XMIC"]
    # Phosphate is no suspended solid by the model's own TSS; the biomass is.
    factors = saved["spec"]["units"]["clarifier"]["tss_factors"]
    assert (factors["PART"], factors["XMIC"], factors["XS"]) == (0.0, 0.75, 0.75)
    plant = Plant.from_spec(bsm1_project)
    assert plant.check().warnings == []

    child = bsm1_project.parent / "models" / "child.yaml"
    child.write_text("model: {name: child, extends: mine.yaml}\n")
    spec = saved["spec"]
    spec["models"]["child"] = {"source": "models/child.yaml"}
    for unit in spec["units"].values():
        if unit.get("model") == "mine" and unit["kind"] != "influent":
            unit["model"] = "child"
    more = {"species": {"XNEW": solid}}
    found = save_model_edits(
        spec, bsm1_project, model="mine", edits=more, dry_run=True)["references"]
    assert [r["message"] for r in found if r["action"] == "add"] == [
        "clarifier: XNEW is added to its particulate species, but is not counted as suspended "
        "solids: its composition gives no COD"]


def test_a_flowsheet_read_without_the_model_or_tables_reports_what_it_can(tmp_path):
    """A control law is read only with the model it senses; an unreadable law
    or channel, a missing table and a translator of an unknown kind are the
    flowsheet check's to report."""
    spec = _report_spec(tmp_path)
    spec["connections"][2]["translator"]["kind"] = "asm3_to_adm1"
    found = species_references(spec, "asm1", removed=["SNH"])  # feed.csv is not where it looks
    assert {"table"}.isdisjoint(r["path"][1] for r in found if r["path"][0] == "units")
    assert ["connections", 2, "translator"] not in [r["path"] for r in found]
    spec["units"]["table"]["series"] = "missing.csv"
    spec["units"]["probe2"]["measured"] = "N = [SNH"
    found = species_references(spec, "asm1", removed=["SNH"], base_dir=tmp_path)
    units = {r["path"][1] for r in found if r["path"][0] == "units"}
    assert {"law", "table", "probe2"}.isdisjoint(units) and "probe" in units
    spec["units"]["law"]["law"] = "k * ([SNH] - "
    found = species_references(spec, "asm1", removed=["SNH"],
                               compiled=aquakin.load_model("asm1"), base_dir=tmp_path)
    assert "law" not in {r["path"][1] for r in found if r["path"][0] == "units"}


def test_a_save_that_a_reference_blocks_writes_nothing(bsm1_project):
    spec = load_spec_file(bsm1_project)
    spec["units"]["tank3"]["aeration"]["species"] = "SO"
    edits = {"remove": {"species": ["SO"]}}
    blocking = species_references(spec, "asm1", removed=["SO"], base_dir=bsm1_project.parent)
    assert any(r["action"] == "block" for r in blocking)
    before = bsm1_project.read_bytes()
    with pytest.raises(ModelEditError, match="uses SO, which these edits remove"):  # first
        save_model_edits(spec, bsm1_project, model="asm1", edits=edits, name="asm1_x")
    other = [{"path": ["studies", "s"], "species": "XND", "action": "block",
              "message": "study 's': observables.0.channels.0 names XND"}]
    plan = plan_model_save(spec, bsm1_project, model="asm1", edits=NO_XND, name="asm1_x")
    assert not any(r["action"] == "block" for r in plan.references)
    plan.references += other
    planned = write_model_save(plan, dry_run=True)
    assert planned["references"][-1] == other[0]
    with pytest.raises(SpeciesReferenceError, match=re.escape(
            "the edits remove species still named: study 's': observables.0.channels.0 names XND"
    )) as caught:
        write_model_save(plan)
    assert caught.value.references == planned["references"]
    assert bsm1_project.read_bytes() == before
    assert not (bsm1_project.parent / "models").exists()


def test_each_translator_names_the_species_of_the_models_it_joins():
    from aquakin.plant.interfaces import ADM1toASM1, ASM1toADM1

    asm1, adm1 = aquakin.load_model("asm1").species, aquakin.load_model("adm1").species
    assert set(ASM1toADM1.SOURCE_SPECIES) == set(asm1) and set(ASM1toADM1.TARGET_SPECIES) < set(adm1)
    assert ADM1toASM1.SOURCE_SPECIES == ASM1toADM1.TARGET_SPECIES
    assert ADM1toASM1.TARGET_SPECIES == ASM1toADM1.SOURCE_SPECIES


# ---------------------------------------------------------------------------
# Published parameter sets, for the editor's model panel
# ---------------------------------------------------------------------------


def test_a_document_lists_the_sets_of_its_model_and_of_the_shipped_model_it_extends(tmp_path):
    shipped = model_document("asm3")["parameter_sets"]
    assert [s["name"] for s in shipped] == [s.name for s in aquakin.parameter_sets("asm3")]
    assert shipped[0]["temperature"] == "at 20 degC"
    child = tmp_path / "mine.yaml"
    child.write_text("model: {name: mine, extends: asm3}\n")
    assert model_document("mine", child)["parameter_sets"] == shipped
    own = tmp_path / "own.yaml"
    own.write_bytes((Path(__file__).parents[1] / "fixtures" / "simple_model.yaml").read_bytes())
    assert model_document("own", own)["parameter_sets"] == []


def test_the_worker_describes_a_set_as_the_model_loaded_with_it(tmp_path):
    child = tmp_path / "mine.yaml"
    child.write_text(
        "model: {name: mine, extends: asm3}\n"
        "reactions:\n  - {name: Hydrolysis, rate: 'kH * [XS]'}\n"
    )
    request = {"command": "parameter_set", "model": "asm3"}
    replies = serve_lines(
        {"id": 1, **request, "parameter_set": "koch_2000"},
        {"id": 2, **request, "parameter_set": "koch"},
        {"id": 3, **request, "path": str(child), "parameter_set": "koch_2000"},
    )
    info = replies[0]["result"]
    assert info["model"] == "asm3" and info["covers"] == "partial"
    assert info["values"]["kH"] == "9 [koch_2000, at 20 degC, theta from koch_2000]"
    assert info["values"]["KSTO"] == "0.1 [koch_2000, at 20 degC, not temperature-corrected]"
    assert info["values"]["KALK"].endswith("(0.1 mol/m3)")
    assert info["temperatures"]["kH"] == "20 degC" and "KSTO" not in info["temperatures"]
    assert not replies[1]["ok"] and "no parameter set 'koch'" in replies[1]["error"]
    changed = replies[2]["result"]
    assert info["cautions"] == [] and len(changed["cautions"]) == 1
    assert "changes a rate that uses kH" in changed["cautions"][0]


def test_a_model_loaded_without_a_set_has_no_published_values():
    assert published_values(aquakin.load_model("asm3")) == {}


# ---------------------------------------------------------------------------
# An edited value the flowsheet has its own value for
# ---------------------------------------------------------------------------


def _plant_value(path, name):
    """The value the plant of ``path`` runs ``name`` with, by default."""
    plant = Plant.from_spec(path)
    return float(plant.default_parameters()[plant.parameter_index(name)])


def test_an_edited_value_is_the_one_the_plant_runs(bsm1_project):
    """BSM1's flowsheet has its own muA; an edit of the model's muA replaces it,
    and the flowsheet's other values stay (#1904)."""
    write_benchmark_values_as_own(bsm1_project)
    spec = load_spec_file(bsm1_project)
    own = dict(spec["models"]["asm1"]["parameters"])
    assert own["muA"] == 0.5
    out = save_model_edits(
        spec, bsm1_project, model="asm1", name="mine",
        edits={"parameters": {"muA": {"value": " 0.40"}, "KNH_A": {"description": "half saturation"}}},
    )
    assert out["warning"] is None
    assert spec["models"]["asm1"]["parameters"] == own  # the caller's spec is left alone
    saved = yaml.safe_load(bsm1_project.read_text())["models"]["mine"]["parameters"]
    assert saved == {**own, "muA": 0.4}
    assert _plant_value(bsm1_project, "mine.muA") == 0.4
    assert _plant_value(bsm1_project, "mine.KNH_A") == own["KNH_A"]


def test_an_edited_value_of_a_reactions_own_parameter_is_the_one_the_plant_runs(decay_project):
    spec = load_spec_file(decay_project)
    spec["models"]["simple_decay"]["parameters"] = {"A_to_B.k": 0.3}
    save_model_edits(
        spec, decay_project, model="simple_decay",
        edits={"reactions": {"A_to_B": {"parameters": {"k": {"value": "0.2"}}}}},
    )
    assert _plant_value(decay_project, "simple_decay.A_to_B.k") == 0.2


def test_an_edited_value_replaces_the_flowsheets_own_over_a_parameter_set(bsm1_project):
    """The flowsheet's own values go on top of a set's, so an edit of one takes
    effect, and so does an edit of a value only the set gives, which becomes the
    flowsheet's own (#1980)."""
    write_benchmark_values_as_own(bsm1_project)
    spec = load_spec_file(bsm1_project)
    ref = spec["models"]["asm1"]
    ref["parameter_set"], ref["sha256"] = "bsm", None
    del ref["parameters"]["muH"]
    out = save_model_edits(
        spec, bsm1_project, model="asm1", name="mine",
        edits={"parameters": {"muA": {"value": "0.4"}, "muH": {"value": "5"}}},
    )
    assert _plant_value(bsm1_project, "mine.muA") == 0.4
    assert out["warning"] is None
    assert _plant_value(bsm1_project, "mine.muH") == 5.0


def test_a_unit_that_breaks_the_benchmarks_set_is_refused(bsm1_project):
    """A new BSM1 project loads ``asm1`` with the benchmark's set: a rate per hour
    would take its value out of the bounds, and the flowsheet would not load (#2200)."""
    before = bsm1_project.read_bytes()
    with pytest.raises(ModelEditError, match=r"'bsm'.*muH is 0\.1667 1/h.*outside bounds"):
        save_model_edits(load_spec_file(bsm1_project), bsm1_project, model="asm1", name="mine",
                         edits={"parameters": {"muH": {"units": "1/h"}}})  # fmt: skip
    assert bsm1_project.read_bytes() == before
    assert not (bsm1_project.parent / "models").exists()


@pytest.mark.parametrize(("unit", "shown"), [("kg_COD/m3", "kg_COD/m3"), ("", "no unit")])
def test_a_new_unit_the_sets_value_cannot_be_converted_to_is_refused(bsm1_project, unit, shown):
    """The set's number would be kept under a unit of another quantity (#2230).
    Loading the model without the set, as the refusal says, lets it be saved."""
    before = bsm1_project.read_bytes()
    request = {"model": "asm1", "name": "mine", "edits": {"parameters": {"muH": {"units": unit}}}}
    with pytest.raises(ModelEditError, match=f"'bsm'.*gives muH in 1/d.*converted to {shown}") as e:
        save_model_edits(load_spec_file(bsm1_project), bsm1_project, **request)
    assert [p["field"] for p in e.value.errors] == ["parameters.muH"]
    assert bsm1_project.read_bytes() == before
    assert not (bsm1_project.parent / "models").exists()

    spec = load_spec_file(bsm1_project)
    del spec["models"]["asm1"]["parameter_set"], spec["models"]["asm1"]["sha256"]
    save_model_edits(spec, bsm1_project, **request)
    saved = yaml.safe_load((bsm1_project.parent / "models" / "mine.yaml").read_text())
    assert saved["parameters"]["muH"]["units"] == unit


def test_a_model_that_had_such_a_unit_can_still_be_edited(bsm1_project):
    """Only the edits' own units are refused: a model saved with one before
    (#2230) can have its other values edited, and the unit put right."""
    models = bsm1_project.parent / "models"
    models.mkdir()
    (models / "mine.yaml").write_text(
        "model: {name: mine, extends: asm1}\nparameters: {muH: {units: kg_COD/m3}}\n"
    )
    spec = load_spec_file(bsm1_project)
    for unit in spec["units"].values():
        if unit.get("model") == "asm1":
            unit["model"] = "mine"
    spec["models"] = {"mine": {"source": "models/mine.yaml", "parameter_set": "bsm"}}
    for edit in ({"muA": {"value": "0.4"}}, {"muH": {"units": "1/d"}}):
        save_model_edits(spec, bsm1_project, model="mine", edits={"parameters": edit})
    saved = yaml.safe_load((models / "mine.yaml").read_text())["parameters"]
    assert saved["muH"] == {"units": "1/d"} and saved["muA"]["value"] == 0.4


def test_the_matrix_at_a_flowsheets_values_is_the_one_its_plant_runs(tmp_path):
    """The worker's matrix at a flowsheet's own values, over the model's, over a
    set's, and for a model file."""
    child = tmp_path / "mine.yaml"
    child.write_text("model: {name: mine, extends: asm1}\n")
    request = {"command": "matrix_values", "model": "asm1", "parameters": {"Y_H": 0.5}}
    replies = serve_lines(
        {"id": 1, **request},
        {"id": 2, **request, "parameter_set": "petersen_2002_zele"},
        {"id": 3, **request, "path": str(child)},
        {"id": 4, **request, "parameters": {"no_such": 1.0}},
    )
    zele = aquakin.load_model("asm1", parameter_set="petersen_2002_zele")
    models = (aquakin.load_model("asm1"), zele, aquakin.load_model("asm1"))
    for reply, model in zip(replies[:3], models, strict=True):
        stoich = np.asarray(model.compute_stoich(model.parameter_values({"Y_H": 0.5})))
        for row, coefficients in zip(reply["result"]["reactions"], stoich, strict=True):
            shown = [float(c["value"] or 0.0) for c in row["cells"]]
            np.testing.assert_allclose(shown, coefficients, rtol=1e-3)
    assert not replies[3]["ok"] and "no_such" in replies[3]["error"]
