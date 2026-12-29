"""The model panel: a model's reactions and parameters edited, checked in the
background and saved, driven through an ``Editor`` without a browser
(``tests/browser/test_model_panel.py`` drives the page itself).

The draft logic (:mod:`aquakin_ui.model_form`) is pure and tested on its own;
the editor tests answer through aquakin in this process (``InProcessWorker``).
"""

import asyncio
import copy
import itertools
import json

import pytest
import yaml
from trame.app import get_server

from aquakin_ui import model_form
from aquakin_ui.app import Editor

from .conftest import PROJECTS
from .inprocess import InProcessWorker
from .waiting import until

_names = itertools.count()

#: A small model document, as the worker's ``model_document`` gives it.
DOCUMENT = {
    "name": "m",
    "source": "shipped",
    "path": None,
    "sha256": None,
    "extends": None,
    "reactions": [
        {
            "name": "growth",
            "description": "",
            "rate": "mu * [S]",
            "stoichiometry": [{"species": "S", "value": "-1 / Y"}, {"species": "X", "value": "1.0"}],
        },
        {"name": "decay", "description": "", "rate": "b * [X]",
         "stoichiometry": [{"species": "X", "value": "-1.0"}]},
    ],
    "parameters": [
        {"name": "mu", "reaction": None, "value": "6.0", "units": "1/d", "description": ""},
        {"name": "b", "reaction": "decay", "value": "0.6", "units": "1/d", "description": ""},
    ],
    "species": ["S", "X"],
    "conditions": ["T"],
    "expressions": [],
    "species_details": [
        {"name": "S", "description": "substrate", "units": "g/m3", "phase": "soluble",
         "default_concentration": "0.0", "composition": {"COD": "1"}},
        {"name": "X", "description": "", "units": "g/m3", "phase": "particulate",
         "default_concentration": "0.0", "composition": {"COD": "1", "N": "0.08"}},
    ],
    "elements": ["COD", "N"],
    "phases": ["soluble", "particulate", "gas"],
}


# -- the draft ---------------------------------------------------------------


def test_an_untouched_draft_has_no_edits_and_whitespace_is_not_an_edit():
    draft = model_form.draft_of(DOCUMENT)
    assert model_form.edits(DOCUMENT, draft) == {}
    draft["reactions"][0]["rate"] = "  mu * [S] "
    draft["parameters"][0]["value"] = "6.0 "
    assert model_form.edits(DOCUMENT, draft) == {}


def test_the_edits_hold_only_what_changed_where_aquakin_reads_it():
    draft = model_form.draft_of(DOCUMENT)
    draft["reactions"][0]["rate"] = "2 * mu * [S]"
    draft["reactions"][0]["stoichiometry"][0]["value"] = "-1/Y "
    draft["parameters"][0]["units"] = "1/day"
    draft["parameters"][1]["value"] = "0.5"
    draft = model_form.add_parameter(draft, "k")
    draft["parameters"][-1]["value"] = "3"
    draft["parameters"][-1]["description"] = "half saturation"
    assert model_form.edits(DOCUMENT, draft) == {
        "reactions": {
            "growth": {"rate": "2 * mu * [S]", "stoichiometry": {"S": "-1/Y"}},
            "decay": {"parameters": {"b": {"value": "0.5"}}},
        },
        "parameters": {
            "mu": {"units": "1/day"},
            "k": {"value": "3", "description": "half saturation"},
        },
    }
    assert model_form.added(draft) == ["k"]
    assert model_form.expressions(model_form.edits(DOCUMENT, draft)) == [
        {"field": "reactions.growth.rate", "expression": "2 * mu * [S]", "kind": "rate",
         "reaction": "growth"},
        {"field": "reactions.growth.stoichiometry.S", "expression": "-1/Y",
         "kind": "stoichiometry", "reaction": "growth"},
    ]


def test_each_reaction_holds_an_entry_per_species_those_it_names_first():
    draft = model_form.draft_of(DOCUMENT)
    assert draft["reactions"][1]["stoichiometry"] == [
        {"species": "X", "value": "-1.0", "listed": True},
        {"species": "S", "value": "", "listed": False},
    ]
    assert [e["species"] for e in draft["reactions"][0]["stoichiometry"]] == ["S", "X"]
    assert draft["reactions"][0]["new"] is False


def test_coefficients_given_and_emptied_are_added_and_removed():
    draft = model_form.draft_of(DOCUMENT)
    draft["reactions"][0]["stoichiometry"][1]["value"] = " "  # growth's X emptied
    draft["reactions"][1]["stoichiometry"][1]["value"] = "0.5"  # decay given S
    edits = model_form.edits(DOCUMENT, draft)
    assert edits == {"reactions": {"growth": {"stoichiometry": {"X": None}},
                                   "decay": {"stoichiometry": {"S": "0.5"}}}}
    assert model_form.expressions(edits) == [
        {"field": "reactions.decay.stoichiometry.S", "expression": "0.5",
         "kind": "stoichiometry", "reaction": "decay"},
    ]


def test_a_reaction_added_and_one_removed_are_in_the_edits():
    draft = model_form.add_reaction(model_form.draft_of(DOCUMENT), DOCUMENT["species"])
    new = draft["reactions"][-1]
    assert new == {"name": "", "description": "", "rate": "", "new": True, "stoichiometry": [
        {"species": "S", "value": "", "listed": False},
        {"species": "X", "value": "", "listed": False},
    ]}
    new["name"], new["rate"] = " uptake ", "mu * [S]"
    new["stoichiometry"][0]["value"] = "-1"
    draft = model_form.remove_reaction(draft, 1)  # decay, and its own parameter b
    assert [p["name"] for p in draft["parameters"]] == ["mu"]
    edits = model_form.edits(DOCUMENT, draft)
    assert edits == {
        "reactions": {"uptake": {"new": True, "rate": "mu * [S]", "stoichiometry": {"S": "-1"}}},
        "remove": {"reactions": ["decay"]},
    }
    assert model_form.expressions(edits) == [
        {"field": "reactions.uptake.rate", "expression": "mu * [S]", "kind": "rate",
         "reaction": "uptake"},
        {"field": "reactions.uptake.stoichiometry.S", "expression": "-1",
         "kind": "stoichiometry", "reaction": "uptake"},
    ]
    draft["reactions"][1]["description"] = "uptake of S"
    assert model_form.edits(DOCUMENT, draft)["reactions"]["uptake"]["description"] == "uptake of S"
    # A new reaction is removed without touching the model's parameters.
    assert model_form.remove_reaction(draft, 1)["parameters"] == draft["parameters"]


def test_an_edit_to_a_removed_reactions_parameter_goes_with_it():
    draft = model_form.draft_of(DOCUMENT)
    draft["parameters"][1]["value"] = "0.5"  # decay's b
    draft["reactions"].pop(1)  # as the page leaves it, the row still there
    assert model_form.edits(DOCUMENT, draft) == {"remove": {"reactions": ["decay"]}}


def test_a_new_reactions_errors_go_under_its_name():
    draft = model_form.add_reaction(model_form.draft_of(DOCUMENT), DOCUMENT["species"])
    draft["reactions"][2]["name"] = "uptake"
    errors = [
        {"field": "reactions.uptake.name", "error": "bad name"},
        {"field": "reactions.uptake.stoichiometry", "error": "needs a coefficient"},
        {"field": "reactions.uptake.stoichiometry.X", "error": "bad coefficient"},
    ]
    assert model_form.field_errors(errors, draft) == (
        {"name.2": "bad name", "stoich.2.1": "bad coefficient"}, []
    )
    assert model_form.draft_errors(draft) == {}


#: A new species as the worker's ``new_species`` fills it in.
N2 = {"name": "N2", "description": "", "units": "g/m3", "phase": "gas",
      "default_concentration": "0", "composition": {"COD": "", "N": ""}}


def test_a_species_added_and_one_removed_are_in_the_edits():
    draft = model_form.remove_species(model_form.add_species(model_form.draft_of(DOCUMENT), N2),
                                      "S")
    assert [d["name"] for d in draft["species"]] == ["X", "N2"]
    # Every reaction holds an entry for the new species and none for the removed one.
    assert [[e["species"] for e in r["stoichiometry"]] for r in draft["reactions"]] == [
        ["X", "N2"], ["X", "N2"]]
    draft["species"][1]["composition"]["N"] = " 1 "
    draft["species"][1]["description"] = "nitrogen gas"
    draft["reactions"][1]["stoichiometry"][1]["value"] = "0.5"
    edits = model_form.edits(DOCUMENT, draft)
    assert edits == {
        "species": {"N2": {"new": True, "units": "g/m3", "phase": "gas",
                           "default_concentration": "0", "description": "nitrogen gas",
                           "composition": {"N": "1"}}},
        "reactions": {"decay": {"stoichiometry": {"N2": "0.5"}}},
        "remove": {"species": ["S"]},
    }
    assert model_form.added_species(draft) == ["N2"]
    assert model_form.removed_species(DOCUMENT, draft) == ["S"]
    assert model_form.expressions(edits) == [
        {"field": "species.N2.composition.N", "expression": "1", "kind": "composition",
         "reaction": None},
        {"field": "reactions.decay.stoichiometry.N2", "expression": "0.5",
         "kind": "stoichiometry", "reaction": "decay"},
    ]


def test_a_new_species_without_contents_contains_nothing_and_one_removed_again_is_no_edit():
    draft = model_form.add_species(model_form.draft_of(DOCUMENT), {**N2, "units": " "})
    assert model_form.edits(DOCUMENT, draft) == {"species": {"N2": {
        "new": True, "units": "", "phase": "gas", "default_concentration": "0",
        "composition": {}}}}
    plain = model_form.add_species(model_form.draft_of(DOCUMENT), {**N2, "composition": None})
    assert "composition" not in model_form.edits(DOCUMENT, plain)["species"]["N2"]
    assert model_form.edits(DOCUMENT, model_form.remove_species(draft, "N2")) == {}


def test_a_new_species_errors_go_under_its_fields():
    draft = model_form.add_species(model_form.draft_of(DOCUMENT), N2)
    errors = [
        {"field": "species.N2.name", "error": "bad name"},
        {"field": "species.N2.units", "error": "give units"},
        {"field": "species.N2.composition.N", "error": "bad content"},
        {"field": "species.N2.composition", "error": "give contents"},
        {"field": "species.N2", "error": "bad field"},
        {"field": "species.S", "error": "not new"},
    ]
    assert model_form.field_errors(errors, draft) == (
        {"species.2.name": "bad name", "species.2.units": "give units",
         "species.2.composition.N": "bad content", "species.2.composition": "give contents",
         "species.2": "bad field"},
        ["species.S: not new"],
    )


def test_a_new_reaction_named_as_another_is_the_drafts_own_error():
    draft = model_form.add_reaction(model_form.draft_of(DOCUMENT), DOCUMENT["species"])
    draft = model_form.add_reaction(draft, DOCUMENT["species"])
    draft["reactions"][2]["name"] = "decay"
    draft["reactions"][3]["name"] = "decay "
    assert model_form.draft_errors(draft) == {
        "name.2": "another reaction is named 'decay'",
        "name.3": "another reaction is named 'decay'",
    }
    draft["reactions"][2]["name"] = ""
    draft["reactions"][3]["name"] = ""
    assert model_form.draft_errors(draft) == {}  # aquakin asks for each name


def test_errors_go_under_their_field_or_the_model():
    draft = model_form.add_parameter(model_form.draft_of(DOCUMENT), "k")
    errors = [
        {"field": "reactions.growth.rate", "error": "bad rate"},
        {"field": "reactions.decay.stoichiometry.X", "error": "bad coefficient"},
        {"field": "parameters.mu", "error": "outside bounds"},
        {"field": "reactions.decay.parameters.b.value", "error": "not a number"},
        {"field": "parameters.k.value", "error": "needs a value"},
        {"field": "model", "error": "does not compile"},
        {"field": "reactions.gone", "error": "no such reaction"},
    ]
    shown, general = model_form.field_errors(errors, draft)
    assert shown == {
        "rate.0": "bad rate",
        "stoich.1.0": "bad coefficient",
        "param.0": "outside bounds",
        "param.1": "not a number",
        "param.2": "needs a value",
    }
    assert general == ["does not compile", "reactions.gone: no such reaction"]


def test_a_caret_marks_the_position_and_uses_are_one_line():
    assert model_form.pointer("mu * ([S]", 9) == "mu * ([S]\n         ^"
    assert model_form.pointer("mu", None) == ""
    refs = {"species": ["S"], "parameters": ["mu", "K"], "conditions": [], "expressions": []}
    assert model_form.uses(refs) == "species S · parameters mu, K"


@pytest.mark.parametrize(
    "flowsheet, name", [("BSM1", "asm1_bsm1"), ("My plant (v2)", "asm1_my_plant_v2"), ("--", "asm1_edited")]
)
def test_the_new_model_name_proposed_follows_the_flowsheet(flowsheet, name):
    assert model_form.proposed_name("asm1", flowsheet) == name
    assert model_form.proposed_name("asm1", flowsheet, {name, f"{name}_2"}) == f"{name}_3"


# -- the editor --------------------------------------------------------------


@pytest.fixture
def bsm1(tmp_path):
    """A writable copy of the BSM1 project, and an editor on it."""
    path = tmp_path / "flowsheet.yaml"
    path.write_bytes((PROJECTS / "bsm1" / "flowsheet.yaml").read_bytes())
    server = get_server(name=f"aquakin-ui-model-{next(_names)}", client_type="vue3")
    worker = InProcessWorker()
    return Editor(server, worker=worker, path=path), worker, path


def _check(ed, draft):
    """Send the page's draft as a field losing focus does, and wait for the checks."""

    async def go():
        ed.model_edited(draft)
        await until(lambda: not ed.state.checking)

    asyncio.run(go())


def _draft(ed):
    return copy.deepcopy(ed.state.model_draft)


def _reaction(draft, name):
    return next(i for i, r in enumerate(draft["reactions"]) if r["name"] == name)


def test_the_panel_offers_the_flowsheets_models_and_shows_one(bsm1):
    ed, worker, _ = bsm1
    assert ed.state.model_choices == ["asm1"]
    ed.state.panel = "model"
    ed.state.ready()
    ed.state.flush()  # the tab's change handler opens the flowsheet's model
    assert ed.state.model_name == "asm1"
    assert "is a shipped model" in ed.state.model_source
    draft = ed.state.model_draft
    assert [r["name"] for r in draft["reactions"]][:2] == [
        "aerobic_growth_heterotrophs", "anoxic_growth_heterotrophs"
    ]
    assert "revision" in draft and not ed.state.model_dirty
    assert ed.state.model_names["conditions"] == ["T"]
    assert worker.count("model_document") == 1


def test_an_edit_is_checked_in_the_background_with_its_error_placed(bsm1):
    ed, worker, _ = bsm1
    ed.open_model("asm1")
    draft = _draft(ed)
    i = _reaction(draft, "decay_heterotrophs")
    draft["reactions"][i]["rate"] = "bH * ([XB_H]"
    _check(ed, draft)
    key = f"rate.{i}"
    assert "at position 12" in ed.state.model_errors[key]
    assert ed.state.model_pointers[key] == "bH * ([XB_H]\n            ^"
    assert not ed.state.model_valid
    assert worker.count("check_model_edits") == 0  # an unreadable rate is not loaded whole

    draft["reactions"][i]["rate"] = "2 * bH * [XB_H]"
    _check(ed, draft)
    assert ed.state.model_errors == {} and ed.state.model_general == []
    assert ed.state.model_uses[key] == "species XB_H · parameters bH"
    assert ed.state.model_valid and worker.count("check_model_edits") == 1

    _check(ed, draft)  # nothing new to ask: every answer is cached
    assert worker.count("check_expression") == 2 and worker.count("check_model_edits") == 1


def test_an_unknown_parameter_is_offered_as_a_new_row(bsm1):
    ed, _, _ = bsm1
    ed.open_model("asm1")
    draft = _draft(ed)
    i = _reaction(draft, "decay_heterotrophs")
    draft["reactions"][i]["rate"] = "k_decay * [XB_H]"
    _check(ed, draft)
    assert ed.state.model_offers == ["k_decay"]
    assert ed.state.model_errors[f"rate.{i}"].startswith("'k_decay' is not a parameter")

    async def add():
        ed.add_model_parameter(_draft(ed), "k_decay")
        await until(lambda: not ed.state.checking)

    asyncio.run(add())
    draft = _draft(ed)
    row = draft["parameters"][-1]
    assert row == {"name": "k_decay", "reaction": None, "value": "", "units": "",
                   "description": "", "new": True}
    assert ed.state.model_offers == [] and ed.state.model_dirty
    assert ed.state.model_errors == {f"param.{len(draft['parameters']) - 1}": "a new parameter needs a value"}
    row["value"] = "0.3"
    _check(ed, draft)
    assert ed.state.model_valid


def test_a_whole_model_error_is_shown_and_blocks_apply(bsm1):
    ed, worker, path = bsm1
    ed.open_model("asm1")
    draft = _draft(ed)
    muH = next(p for p in draft["parameters"] if p["name"] == "muH")
    muH["value"] = "100"
    _check(ed, draft)
    k = draft["parameters"].index(muH)
    assert "outside bounds" in ed.state.model_errors[f"param.{k}"]
    before = path.read_bytes()
    ed.apply_model(draft)
    assert ed.state.message == "the edits do not make a valid model; the panel shows why"
    assert path.read_bytes() == before and not (path.parent / "models").exists()
    assert worker.count("save_model_edits") == 0


def test_a_shipped_model_is_saved_as_a_new_model_named_in_a_dialog(bsm1):
    ed, worker, path = bsm1
    ed.open_model("asm1")
    draft = _draft(ed)
    i = _reaction(draft, "decay_heterotrophs")
    draft["reactions"][i]["rate"] = "2 * bH * [XB_H]"
    ed.apply_model(draft)  # checked and planned at once, unchecked before
    assert ed.state.model_dialog_open
    assert ed.state.model_new_name == "asm1_bsm1"
    assert ed.state.model_dialog_units == [u for u, x in ed.doc.units.items()
                                           if x.settings.get("model") == "asm1"]
    assert not (path.parent / "models").exists()  # the plan wrote nothing

    ed.plan_model_name("asm3")
    assert "'asm3' is the name of a shipped model" in ed.state.model_dialog_error
    ed.answer_model_dialog("save", "asm3")
    assert ed.state.model_dialog_open and "shipped model" in ed.state.model_dialog_error
    ed.plan_model_name("asm1_bsm1")
    assert ed.state.model_dialog_error == "" and len(ed.state.model_dialog_units) == 10

    ed.answer_model_dialog("save", "asm1_bsm1")
    assert not ed.state.model_dialog_open
    written = yaml.safe_load((path.parent / "models" / "asm1_bsm1.yaml").read_text())
    assert written["reactions"] == [{"name": "decay_heterotrophs", "rate": "2 * bH * [XB_H]"}]
    spec = yaml.safe_load(path.read_text())
    assert list(spec["models"]) == ["asm1_bsm1"]
    assert {u.settings["model"] for u in ed.doc.units.values()} == {"asm1_bsm1"}
    assert not ed._unsaved()
    # The panel now shows the new project model, the edit part of it.
    assert ed.state.model_name == "asm1_bsm1" and "Apply writes the edits into" in ed.state.model_source
    assert ed.state.model_draft["reactions"][i]["rate"] == "2 * bH * [XB_H]"
    assert ed.state.message.startswith("saved model asm1_bsm1")


def _apply_decay(ed, rate):
    """Apply an edited decay rate to the model on show."""
    draft = _draft(ed)
    draft["reactions"][_reaction(draft, "decay_heterotrophs")]["rate"] = rate
    ed.apply_model(draft)


@pytest.mark.parametrize("edited_before", [False, True])
def test_one_undo_takes_back_an_applied_model_and_no_other_edit(bsm1, edited_before):
    ed, _, _ = bsm1
    first = dict(ed.doc.units["tank1"].position)
    if edited_before:
        ed.on_move([{"id": "tank1", "position": {"x": 999.0, "y": 0.0}}])
    place = dict(ed.doc.units["tank1"].position)
    models = ed.doc.unit_models()
    ed.open_model("asm1")
    _apply_decay(ed, "2 * bH * [XB_H]")
    ed.answer_model_dialog("save", "asm1_bsm1")
    assert set(ed.doc.unit_models().values()) == {"asm1_bsm1"} and ed.state.can_undo

    ed.undo()
    assert ed.doc.unit_models() == models and ed.doc.units["tank1"].position == place
    assert ed.state.message.startswith("undone: ") and "tank1" in ed.state.message
    assert ed.state.message.endswith(" on asm1 again")
    assert ed.state.model_choices == ["asm1"] and ed.state.model_name is None
    assert ed.state.can_undo == edited_before
    assert ed._unsaved()  # the file still names the applied model
    if edited_before:
        ed.state.message = ""
        ed.undo()
        assert ed.doc.units["tank1"].position == first
        assert ed.state.message == ""  # no unit changed model


def test_undoing_an_applied_model_in_its_tab_shows_the_model_the_units_are_on(bsm1):
    ed, _, _ = bsm1
    ed.state.panel = "model"
    ed.open_model("asm1")
    _apply_decay(ed, "2 * bH * [XB_H]")
    ed.answer_model_dialog("save", "mine")
    assert ed.state.model_name == "mine"
    ed.undo()
    assert ed.state.model_name == "asm1" and not ed.state.model_dirty
    assert ed.state.model_source.startswith("asm1 is a shipped model")
    draft = ed.state.model_draft
    assert draft["reactions"][_reaction(draft, "decay_heterotrophs")]["rate"] == "rho_hetero_decay"
    assert ed.state.message.endswith(" on asm1 again")


def test_an_edit_of_a_projects_own_model_is_a_step_only_where_the_flowsheet_changes(bsm1):
    """Undo does not touch a model's file, so an edit of that alone is no step; a
    species it takes out of the flowsheet is."""
    ed, _, _ = bsm1
    ed.open_model("asm1")
    _apply_decay(ed, "2 * bH * [XB_H]")
    ed.answer_model_dialog("save", "mine")
    steps = len(ed._history)
    _apply_decay(ed, "3 * bH * [XB_H]")
    assert ed.state.message.startswith("saved model mine") and len(ed._history) == steps

    composition = dict(ed.doc.units["influent"].settings["composition"])
    ed.remove_model_species(_draft(ed), "XND")
    draft = _draft(ed)
    draft["reactions"].pop(_reaction(draft, "hydrolysis_organic_n"))
    ed.apply_model(draft)
    ed.answer_model_dialog("save")
    assert "XND" not in ed.doc.units["influent"].settings["composition"]
    assert len(ed._history) == steps + 1
    ed.undo()
    assert ed.doc.units["influent"].settings["composition"] == composition


def test_edits_made_while_a_model_is_saved_come_back_with_undo(bsm1):
    ed, _, _ = bsm1
    ed.open_model("asm1")
    _apply_decay(ed, "2 * bH * [XB_H]")
    ed.on_move([{"id": "tank1", "position": {"x": 999.0, "y": 0.0}}])  # the dialog is open
    ed.answer_model_dialog("save", "mine")
    assert "Undo brings back edits made to the flowsheet while it saved" in ed.state.message
    assert ed.doc.units["tank1"].position["x"] != 999.0
    ed.undo()
    assert ed.doc.units["tank1"].position["x"] == 999.0


def test_undo_after_saving_into_another_folder_still_finds_the_files(tmp_path):
    """What an undo goes back to names its files from the folder it was in."""
    import shutil

    project = tmp_path / "bsm2"
    shutil.copytree(PROJECTS / "bsm2", project)
    (project / "models").rename(project / "own")
    path = project / "flowsheet.yaml"
    path.write_text(path.read_text().replace("models/asm1_bsm2.yaml", "own/asm1_bsm2.yaml"))
    server = get_server(name=f"aquakin-ui-model-{next(_names)}", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=path)
    ed.on_move([{"id": next(iter(ed.doc.units)), "position": {"x": 999.0, "y": 0.0}}])
    ed.save(path=tmp_path / "other" / "flowsheet.yaml")
    ed.undo()
    assert ed.doc.model_files()["asm1_bsm2"] == str(project / "own" / "asm1_bsm2.yaml")
    assert ed.model_info("asm1_bsm2") is not None


def test_the_name_proposed_is_free_when_an_undone_models_file_stays(bsm1):
    ed, _, path = bsm1
    (path.parent / "models").mkdir()
    (path.parent / "models" / "asm1_bsm1.yaml").write_text("model: {name: asm1_bsm1, extends: asm1}\n")
    ed.open_model("asm1")
    draft = _draft(ed)
    draft["reactions"][_reaction(draft, "decay_heterotrophs")]["rate"] = "2 * bH * [XB_H]"
    ed.apply_model(draft)
    assert ed.state.model_new_name == "asm1_bsm1_2" and ed.state.model_dialog_error == ""


def test_the_matrix_shows_the_model_as_saved(bsm1):
    ed, _, _ = bsm1
    ed.open_model("asm1")
    matrix = ed.state.model_matrix
    assert [s["name"] for s in matrix["species"]][:2] == ["SI", "SS"]
    assert matrix["species"][1]["units"] == "g_COD/m³"
    decay = next(r for r in matrix["reactions"] if r["name"] == "decay_heterotrophs")
    assert decay["rate"] == "rho_hetero_decay"
    xs = [s["name"] for s in matrix["species"]].index("XS")
    assert decay["cells"][xs] == {"text": "1 - f_P", "value": "0.92"}
    assert not ed.state.model_matrix_open and ed.state.model_matrix_view == "written"

    draft = _draft(ed)
    i = _reaction(draft, "decay_heterotrophs")
    j = next(k for k, e in enumerate(draft["reactions"][i]["stoichiometry"]) if e["species"] == "XS")
    draft["reactions"][i]["stoichiometry"][j]["value"] = "1 - 2 * f_P"
    ed.model_edited(draft)
    assert ed.state.model_matrix is matrix  # an unsaved edit is not shown
    ed.apply_model(draft)
    ed.answer_model_dialog("save", "asm1_bsm1")
    decay = next(r for r in ed.state.model_matrix["reactions"] if r["name"] == "decay_heterotrophs")
    assert decay["cells"][xs] == {"text": "1 - 2 * f_P", "value": "0.84"}


def _added(ed):
    """Add a reaction as the matrix's button does, and wait for the checks."""

    async def go():
        ed.add_model_reaction(_draft(ed))
        await until(lambda: not ed.state.checking)

    asyncio.run(go())


def test_reactions_added_and_removed_in_the_editor_are_saved(bsm1):
    ed, worker, path = bsm1
    ed.open_model("asm1")
    _added(ed)
    draft = _draft(ed)
    new = len(draft["reactions"]) - 1
    assert draft["reactions"][new]["new"] and ed.state.model_dirty
    # aquakin names what the new reaction lacks, under its fields: its rate, then
    # (once every expression reads and the whole model is checked) its name.
    assert ed.state.model_errors == {f"rate.{new}": "write an expression"}
    draft["reactions"][new]["rate"] = "kh * [SNH]"
    snh = [e["species"] for e in draft["reactions"][new]["stoichiometry"]].index("SNH")
    draft["reactions"][new]["stoichiometry"][snh]["value"] = "-1"
    _check(ed, draft)
    assert ed.state.model_errors == {f"name.{new}": "name the new reaction"}

    draft["reactions"][new]["name"] = "ammonia_stripping"
    _check(ed, draft)
    assert ed.state.model_errors == {} and ed.state.model_valid

    async def remove():
        ed.remove_model_reaction(draft, _reaction(draft, "decay_autotrophs"))
        await until(lambda: not ed.state.checking)

    asyncio.run(remove())
    names = [r["name"] for r in ed.state.model_draft["reactions"]]
    assert "decay_autotrophs" not in names and names[-1] == "ammonia_stripping"
    assert ed.state.model_valid

    ed.apply_model(_draft(ed))
    ed.answer_model_dialog("save", "asm1_strip")
    written = yaml.safe_load((path.parent / "models" / "asm1_strip.yaml").read_text())
    assert written["remove"] == {"reactions": ["decay_autotrophs"]}
    assert written["reactions"] == [
        {"name": "ammonia_stripping", "rate": "kh * [SNH]", "stoichiometry": {"SNH": -1.0}}
    ]
    assert [r["name"] for r in ed.state.model_draft["reactions"]][-1] == "ammonia_stripping"
    assert not ed.state.model_dirty


def test_adding_a_reaction_before_a_model_is_open_does_nothing(bsm1):
    """The panel's button shows once the flowsheet has a model, which may not be
    read yet: with no model's species to give it, nothing is added."""
    ed, _, _ = bsm1
    draft = {"reactions": [], "parameters": [], "species": []}
    ed.add_model_reaction(draft)
    assert ed._model.draft is None and ed.state.model_draft == draft
    assert not ed.state.model_dirty


def test_two_reactions_of_one_name_are_refused_before_aquakin_is_asked(bsm1):
    ed, worker, path = bsm1
    ed.open_model("asm1")
    _added(ed)
    draft = _draft(ed)
    new = len(draft["reactions"]) - 1
    draft["reactions"][new]["name"] = "ammonification"
    _check(ed, draft)
    assert ed.state.model_errors[f"name.{new}"] == "another reaction is named 'ammonification'"
    ed.apply_model(draft)
    assert ed.state.message == "two reactions have the same name; the panel shows which"
    assert worker.count("save_model_edits") == 0 and not (path.parent / "models").exists()


def test_a_project_model_is_saved_in_place_without_a_dialog(bsm1):
    ed, worker, path = bsm1
    ed.open_model("asm1")
    draft = _draft(ed)
    draft["parameters"][0]["value"] = "5.0"
    ed.apply_model(draft)
    ed.answer_model_dialog("save", "asm1_bsm1")
    model_file = path.parent / "models" / "asm1_bsm1.yaml"
    draft = _draft(ed)
    draft["parameters"][0]["description"] = "maximum growth rate"
    ed.apply_model(draft)
    assert not ed.state.model_dialog_open
    assert yaml.safe_load(model_file.read_text())["parameters"]["muH"] == {
        "value": 5.0, "description": "maximum growth rate"
    }
    assert ed.state.model_draft["parameters"][0]["description"] == "maximum growth rate"
    assert json.loads(json.dumps(yaml.safe_load(path.read_text())["models"]))["asm1_bsm1"][
        "source"
    ] == "models/asm1_bsm1.yaml"


def test_cancelling_the_dialog_writes_nothing(bsm1):
    ed, _, path = bsm1
    ed.open_model("asm1")
    draft = _draft(ed)
    draft["parameters"][0]["value"] = "5.0"
    ed.apply_model(draft)
    ed.answer_model_dialog("cancel")
    assert not ed.state.model_dialog_open and not (path.parent / "models").exists()
    ed.plan_model_name("x")  # no plan any more: nothing to say
    assert ed.state.model_new_name == "asm1_bsm1"


def test_apply_says_why_it_cannot_save(bsm1, tmp_path):
    ed, _, path = bsm1
    ed.open_model("asm1")
    ed.apply_model(_draft(ed))
    assert ed.state.message == "the model has no edits to apply"
    draft = _draft(ed)
    draft["parameters"][0]["value"] = "5.0"
    path.write_text(path.read_text() + "\n# changed elsewhere\n")
    ed.apply_model(draft)
    assert "has changed on disk since it was opened here" in ed.state.message

    server = get_server(name=f"aquakin-ui-model-{next(_names)}", client_type="vue3")
    new = Editor(server, worker=InProcessWorker())
    new.on_dropped({"kind": "cstr", "position": {"x": 0, "y": 0}})
    new.open_model("asm1")
    new.apply_model(draft)
    assert new.state.message.startswith("type where to keep the flowsheet")


def test_a_refused_request_is_shown_not_raised(bsm1):
    ed, worker, _ = bsm1
    worker.refuse["model_document"] = "no such model"
    ed.open_model("asm1")
    assert ed.state.message == "could not read model asm1: no such model"
    del worker.refuse["model_document"]
    ed.open_model("asm1")
    draft = _draft(ed)
    draft["parameters"][0]["value"] = "5.0"
    worker.refuse["check_model_edits"] = "the worker stopped"
    ed.apply_model(draft)
    assert ed.state.message == "could not save model asm1: the worker stopped"
    _check(ed, draft)
    assert ed.state.model_general == ["the worker stopped"]
    worker.refuse["check_expression"] = "the worker stopped"
    i = _reaction(draft, "decay_heterotrophs")
    draft["reactions"][i]["rate"] = "2 * bH * [XB_H]"
    _check(ed, draft)
    assert ed.state.model_errors[f"rate.{i}"] == "the worker stopped"


def test_discarding_draws_the_model_as_it_is(bsm1):
    ed, _, _ = bsm1
    ed.open_model("asm1")
    first = ed.state.model_draft["revision"]
    draft = _draft(ed)
    draft["parameters"][0]["value"] = "5.0"
    _check(ed, draft)
    ed.discard_model_edits()
    assert ed.state.model_draft["parameters"][0]["value"] == "6.0"
    assert ed.state.model_draft["revision"] > first  # reaches a page holding the edit
    assert not ed.state.model_dirty and ed.state.model_errors == {}


def test_the_default_model_is_the_selected_units(bsm1):
    from aquakin_ui.model_panel import _default_model

    ed, _, _ = bsm1
    ed.doc.meta["models"]["adm1"] = {"source": "shipped"}
    ed.doc.units["tank5"].settings["model"] = "adm1"
    ed.publish(checks=False)
    assert ed.state.model_choices == ["asm1", "adm1"]
    ed.state.selected = "tank5"
    assert _default_model(ed) == "adm1"
    ed.state.selected = None
    assert _default_model(ed) == "asm1"


def test_without_a_model_open_discard_and_apply_do_nothing(bsm1):
    ed, worker, _ = bsm1
    ed.discard_model_edits()
    ed.apply_model({"reactions": [], "parameters": []})
    assert ed.state.model_draft == {"reactions": [], "parameters": [], "species": []}
    assert worker.sent[-1][0] != "check_model_edits"


def test_answers_for_a_model_no_longer_shown_are_dropped(bsm1):
    """A model opened while the checks of another were on their way: their
    answers are not shown against the new one's draft."""
    from aquakin_ui.model_panel import ModelPanel

    ed, worker, _ = bsm1
    ed.open_model("asm1")
    draft = _draft(ed)
    i = _reaction(draft, "decay_heterotrophs")
    draft["reactions"][i]["rate"] = "bH * ([XB_H]"
    ask = worker.request

    def opening_another(command, **fields):
        if command == "check_expression":
            ed._model = ModelPanel()  # as open_model's answer would, meanwhile
        return ask(command, **fields)

    worker.request = opening_another
    _check(ed, draft)
    assert ed.state.model_errors == {}


def test_a_project_model_changed_on_disk_is_not_overwritten(bsm1):
    ed, _, path = bsm1
    ed.open_model("asm1")
    draft = _draft(ed)
    draft["parameters"][0]["value"] = "5.0"
    ed.apply_model(draft)
    ed.answer_model_dialog("save", "asm1_bsm1")
    model_file = path.parent / "models" / "asm1_bsm1.yaml"
    model_file.write_text(model_file.read_text() + "# edited elsewhere\n")
    draft = _draft(ed)
    draft["parameters"][0]["value"] = "4.0"
    ed.apply_model(draft)
    assert "has changed on disk since it was opened for editing" in ed.state.message
    assert model_file.read_text().endswith("# edited elsewhere\n")


def test_a_model_the_flowsheet_stops_using_leaves_the_panel(bsm1):
    ed, _, _ = bsm1
    ed.open_model("asm1")
    ed.doc.meta["models"]["adm1"] = {"source": "shipped"}
    for unit in ed.doc.units.values():
        unit.settings["model"] = "adm1"
    ed.publish(checks=False)
    assert ed.state.model_choices == ["adm1"]
    assert ed.state.model_name is None and ed.state.model_draft["reactions"] == []
    assert ed._model.document is None


def test_a_commented_project_model_asks_before_its_comments_go(tmp_path):
    """BSM2's ``asm1_bsm2.yaml`` is commented: Apply shows the save dialog with
    the warning (no name to choose), and saves only when told to."""
    import shutil

    project = tmp_path / "bsm2"
    shutil.copytree(PROJECTS / "bsm2", project)
    server = get_server(name=f"aquakin-ui-model-{next(_names)}", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=project / "flowsheet.yaml")
    model_file = project / "models" / "asm1_bsm2.yaml"
    before = model_file.read_text()
    ed.open_model("asm1_bsm2")
    draft = _draft(ed)
    draft["parameters"][0]["value"] = "4.5"
    ed.apply_model(draft)
    assert ed.state.model_dialog_open and not ed.state.model_dialog_new
    assert ed.state.model_dialog_warning == (
        "Comments in models/asm1_bsm2.yaml will not be kept when it is saved."
    )
    assert model_file.read_text() == before  # nothing written while it asks
    ed.answer_model_dialog("save")
    assert not ed.state.model_dialog_open
    assert yaml.safe_load(model_file.read_text())["parameters"]["muH"]["value"] == 4.5
    assert "#" not in model_file.read_text()


def test_a_model_without_comments_or_made_from_a_shipped_one_has_no_warning(bsm1):
    ed, _, _ = bsm1
    ed.open_model("asm1")
    draft = _draft(ed)
    draft["parameters"][0]["description"] = "growth"
    ed.apply_model(draft)
    assert ed.state.model_dialog_new and ed.state.model_dialog_warning == ""
    ed.answer_model_dialog("save", "asm1_bsm1")
    draft = _draft(ed)  # now asm1_bsm1, a file written without comments
    draft["parameters"][0]["description"] = "growth rate"
    ed.apply_model(draft)
    assert not ed.state.model_dialog_open and ed.state.model_dialog_warning == ""
    assert ed.state.message.startswith("saved model asm1_bsm1")


def test_editing_a_constant_the_flowsheets_set_gives_makes_it_the_flowsheets_own(bsm1):
    """A new BSM1 project loads ``asm1`` with the benchmark's set; the edit goes on
    top of it, and the tab then shows it as the flowsheet's own value (#1980)."""
    ed, _, _ = bsm1
    ed.open_model("asm1")
    draft = _draft(ed)
    muH = next(p for p in draft["parameters"] if p["name"] == "muH")
    muH["value"] = "5.0"
    ed.apply_model(draft)
    assert ed.state.model_dialog_warning == ""
    ed.answer_model_dialog("save", "asm1_bsm1")
    assert ed.state.message.startswith("saved model asm1_bsm1")
    assert ed.doc.model_parameters("asm1_bsm1") == {"muH": 5.0}
    assert ed.state.model_own_values == {"muH": "5.0"}


def test_a_unit_the_flowsheets_set_does_not_fit_is_refused_in_the_dialog(bsm1):
    """The dialog says which value the plant could not load, and saving is refused (#2200)."""
    ed, _, _ = bsm1
    ed.open_model("asm1")
    draft = _draft(ed)
    next(p for p in draft["parameters"] if p["name"] == "KS")["units"] = "kg_COD/m3"
    ed.apply_model(draft)
    assert "parameter set 'bsm', and with it KS is 0.01 kg_COD/m3" in ed.state.model_dialog_error
    ed.answer_model_dialog("save", "asm1_bsm1")
    assert ed.state.model_dialog_open and "KS is 0.01" in ed.state.model_dialog_error
    assert set(ed.doc.meta["models"]) == {"asm1"}


# -- species -------------------------------------------------------------------


def test_a_species_is_added_as_aquakin_fills_it_in_or_its_name_refused(bsm1):
    ed, worker, _ = bsm1
    ed.add_model_species(_draft(ed), "SPO4")  # no model open: nothing to add to
    assert not [c for c, _ in worker.sent if c == "new_species"]
    ed.open_model("asm1")
    ed.state.model_species_name = "SPO4"
    ed.add_model_species(_draft(ed), " SPO4 ")
    draft = _draft(ed)
    assert draft["species"][-1] == {
        "name": "SPO4", "description": "", "units": "g_N/m3", "phase": "soluble",
        "default_concentration": "0", "composition": {"COD": "", "N": ""}, "new": True}
    assert all(r["stoichiometry"][-1] == {"species": "SPO4", "value": "", "listed": False}
               for r in draft["reactions"])
    assert ed.state.model_species_name == "" and ed.state.model_dirty
    ed.add_model_species(draft, "SPO4")
    assert ed.state.model_species_error == "the edits already add a species 'SPO4'"
    ed.add_model_species(draft, "SO")
    assert ed.state.model_species_error == "asm1 already has a species 'SO'"
    worker.refuse["new_species"] = "the worker stopped"
    ed.add_model_species(draft, "XPAO")
    assert ed.state.model_species_error == "the worker stopped"
    assert [d["name"] for d in _draft(ed)["species"]][-1] == "SPO4"


def test_a_species_edit_is_checked_with_the_species_added_and_removed(bsm1):
    ed, worker, _ = bsm1
    ed.open_model("asm1")
    ed.add_model_species(_draft(ed), "SPO4")
    ed.remove_model_species(_draft(ed), "SND")
    draft = _draft(ed)
    assert "SND" not in [d["name"] for d in draft["species"]]
    k = [d["name"] for d in draft["species"]].index("SPO4")
    draft["species"][k]["composition"]["N"] = "1 +"
    i = _reaction(draft, "ammonification")
    draft["reactions"][i]["rate"] = "muH * [SPO4] * [XB_H]"
    _check(ed, draft)
    asked = [f for c, f in worker.sent if c == "check_expression"]
    assert {(f["kind"], tuple(f["species"]), tuple(f["removed_species"])) for f in asked} == {
        ("composition", ("SPO4",), ("SND",)), ("rate", ("SPO4",), ("SND",))}
    assert "at position 3, got the end" in ed.state.model_errors[f"species.{k}.composition.N"]
    assert f"rate.{i}" not in ed.state.model_errors  # the rate may use the species added


def test_a_species_edit_is_saved_after_a_report_of_what_the_flowsheet_loses(bsm1):
    ed, _, path = bsm1
    ed.open_model("asm1")
    ed.add_model_species(_draft(ed), "SPO4")
    draft = _draft(ed)
    k = [d["name"] for d in draft["species"]].index("SPO4")
    draft["species"][k]["units"] = "g_P/m3"
    ed.remove_model_species(draft, "XND")
    draft = _draft(ed)
    draft["reactions"].pop(_reaction(draft, "hydrolysis_organic_n"))
    ed.apply_model(draft)
    assert ed.state.model_dialog_open and ed.state.model_dialog_species
    assert [r["message"] for r in ed.state.model_dialog_references] == [
        "influent: its composition for XND is dropped",
        "clarifier: XND is dropped from its particulate species",
    ]
    ed.answer_model_dialog("save", "asm1_p")
    assert not ed.state.model_dialog_open, ed.state.model_dialog_error
    written = yaml.safe_load((path.parent / "models" / "asm1_p.yaml").read_text())
    assert written["species"] == [{"name": "SPO4", "units": "g_P/m3", "phase": "soluble",
                                   "default_concentration": 0.0, "composition": {}}]
    assert written["remove"]["species"] == ["XND"]
    spec = yaml.safe_load(path.read_text())
    assert "XND" not in spec["units"]["influent"]["composition"]
    assert [d["name"] for d in ed.state.model_draft["species"]][-1] == "SPO4"
    # A project model saves in place, but a species edit still reports first.
    ed.add_model_species(_draft(ed), "SNO2")
    ed.apply_model(_draft(ed))
    assert ed.state.model_dialog_open and not ed.state.model_dialog_new
    assert ed.state.model_dialog_species and ed.state.model_dialog_references == []
    assert "SNO2" not in (path.parent / "models" / "asm1_p.yaml").read_text()


def test_a_study_naming_a_removed_species_is_reported_and_holds_up_the_save(bsm1):
    import shutil

    ed, _, path = bsm1
    shutil.copytree(PROJECTS / "bsm1" / "studies", path.parent / "studies")
    ed.open_model("asm1")
    ed.remove_model_species(_draft(ed), "XND")
    draft = _draft(ed)
    draft["reactions"].pop(_reaction(draft, "hydrolysis_organic_n"))
    ed.apply_model(draft)
    assert [r["message"] for r in ed.state.model_dialog_references
            if r["action"] == "block"] == [
        "study 'dry_weather': its file dry_weather.csv names XND",
        "study 'dry_weather': its file steady_state.yaml names XND",
    ]
    ed.answer_model_dialog("save", "asm1_x")  # the page's Save is disabled; aquakin refuses too
    assert ed.state.model_dialog_open
    assert ed.state.model_dialog_error.startswith("the edits remove species still named:")
    assert not (path.parent / "models").exists()


def test_edits_that_change_no_species_report_nothing(bsm1):
    ed, _, _ = bsm1
    ed.open_model("asm1")
    draft = _draft(ed)
    draft["parameters"][0]["value"] = "5.0"
    ed.apply_model(draft)
    assert ed.state.model_dialog_open  # a shipped model is named first
    assert not ed.state.model_dialog_species and ed.state.model_dialog_references == []
