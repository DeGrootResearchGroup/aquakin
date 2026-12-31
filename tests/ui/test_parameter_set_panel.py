"""The model panel's parameter set: the flowsheet's choice of a published set,
driven through an ``Editor`` without a browser (``tests/browser/test_model_panel.py``
drives the page itself)."""

import copy
import itertools

import pytest
import yaml
from trame.app import get_server

import aquakin
from aquakin_ui.app import Editor
from tests.helpers import write_benchmark_values_as_own

from .conftest import PROJECTS
from .inprocess import InProcessWorker

_names = itertools.count()


@pytest.fixture
def bsm1(tmp_path):
    """An editor on a BSM1 flowsheet that lists its own values for ``asm1``
    and names no set, its model open in the panel."""
    path = tmp_path / "flowsheet.yaml"
    path.write_bytes((PROJECTS / "bsm1" / "flowsheet.yaml").read_bytes())
    write_benchmark_values_as_own(path)
    server = get_server(name=f"aquakin-ui-sets-{next(_names)}", client_type="vue3")
    worker = InProcessWorker()
    ed = Editor(server, worker=worker, path=path)
    ed.open_model("asm1")
    return ed, worker, path


def _ref(ed):
    return ed.doc.to_spec()["models"]["asm1"]


def test_the_menu_lists_the_models_sets_with_the_temperature_each_holds_at(bsm1):
    ed, worker, _ = bsm1
    items = ed.state.model_sets
    assert items[0] == {"title": "The model's own values", "value": ""}
    assert [i["value"] for i in items[1:]] == [s.name for s in aquakin.parameter_sets("asm1")]
    assert "bsm (at 15 degC)" in [i["title"] for i in items]
    assert ed.state.model_set == "" and ed.state.model_set_info is None
    assert worker.count("parameter_set") == 0


def test_a_choice_is_one_edit_of_the_flowsheet_that_undo_takes_back(bsm1):
    ed, worker, _ = bsm1
    before = copy.deepcopy(ed.doc.to_spec())
    own = ed.state.model_values

    ed.choose_parameter_set("petersen_2002_zele")
    assert _ref(ed)["parameter_set"] == "petersen_2002_zele"
    assert "sha256" not in _ref(ed)  # it was of the model with its own values
    info = ed.state.model_set_info
    published = next(s for s in aquakin.parameter_sets("asm1") if s.name == "petersen_2002_zele")
    assert info["source"] == published.source and "starting point" in info["starting_point"]
    assert set(ed.state.model_set_values) == set(published.values)
    text = ed.state.model_set_values["muH"]
    assert text.startswith(f"{published.values['muH'].value:g} [petersen_2002_zele, at ")
    assert "theta from" in text

    ed.choose_parameter_set("petersen_2002_zele")  # the set it has: no edit, no request
    assert len(ed._history) == 1 and worker.count("parameter_set") == 1

    ed.undo()
    assert ed.doc.to_spec() == before
    assert ed.state.model_set == "" and ed.state.model_set_info is None
    assert ed.state.model_set_values == {} and ed.state.model_values == own


def test_the_matrix_takes_its_numbers_from_the_chosen_set(asm3_editor):
    ed = asm3_editor
    before = ed.state.model_values
    ed.choose_parameter_set("koch_2000")
    model = aquakin.load_model("asm3", parameter_set="koch_2000")
    m = model.petersen_matrix()
    expected = {
        r: {
            s: (f"{float(v):.4g}" if text else "")
            for s, text, v in zip(m.species, written, values, strict=True)
        }
        for r, written, values in zip(m.reactions, m.written, m.coefficients, strict=True)
    }
    assert ed.state.model_values == expected != before


@pytest.fixture
def asm3_editor(bsm1):
    """The editor with every unit switched to ASM3, that model open."""
    ed, _, _ = bsm1
    for unit in ed.doc.units.values():
        if "model" in unit.settings:
            unit.settings["model"] = "asm3"
    ed.publish()
    ed.open_model("asm3")
    return ed


def test_a_model_the_flowsheet_has_no_entry_for_yet_can_be_given_a_set(asm3_editor):
    ed = asm3_editor
    assert "asm3" not in ed.doc.meta["models"]
    ed.choose_parameter_set("koch_2000")
    assert ed.doc.to_spec()["models"]["asm3"] == {
        "source": "shipped",
        "parameter_set": "koch_2000",
    }
    ed.choose_parameter_set("")
    assert ed.doc.to_spec()["models"]["asm3"] == {"source": "shipped"}


def test_the_flowsheets_own_values_are_named_and_given_up_when_asked(bsm1):
    ed, _, path = bsm1
    own = dict(_ref(ed)["parameters"])
    ed.use_set_values()  # with no set there is nothing to give up
    assert _ref(ed)["parameters"] == own
    ed.choose_parameter_set("petersen_2002_zele")
    given = set(ed.state.model_set_values)
    assert set(ed.state.model_set_replaced) == given & set(own) != set()

    ed.use_set_values()
    assert ed.state.model_set_replaced == []
    assert _ref(ed).get("parameters", {}) == {k: v for k, v in own.items() if k not in given}
    ed.save()
    saved = yaml.safe_load(path.read_text())["models"]["asm1"]
    assert saved["parameter_set"] == "petersen_2002_zele"
    plant = aquakin.Plant.from_spec(path)
    muH = plant.default_parameters()[plant._plant_param_index()["asm1.muH"]]
    published = next(s for s in aquakin.parameter_sets("asm1") if s.name == "petersen_2002_zele")
    assert float(muH) == published.values["muH"].value != own["muH"]

    ed.undo()
    assert set(ed.state.model_set_replaced) == given & set(own)


def test_an_unsaved_draft_is_left_alone_by_a_choice_and_its_undo(bsm1):
    ed, _, _ = bsm1
    draft = copy.deepcopy(ed.state.model_draft)
    draft["parameters"][0]["value"] = "7.5"
    ed.model_edited(draft)
    ed.choose_parameter_set("bsm")
    ed.undo()
    assert ed._model.draft["parameters"][0]["value"] == "7.5"


def test_a_set_the_model_does_not_have_is_shown_with_aquakins_reason(bsm1):
    ed, _, _ = bsm1
    ed.doc.set_parameter_set("asm1", "koch_2000")  # as a file written by hand may say
    ed.publish()
    assert ed.state.model_set == "koch_2000"
    assert "It was published for 'asm3'" in ed.state.model_set_error
    assert ed.state.model_set_info is None
    ed.choose_parameter_set("")
    assert ed.state.model_set_error == ""


def test_an_answer_for_a_set_no_longer_chosen_is_dropped(bsm1, monkeypatch):
    ed, _, _ = bsm1
    waiting = []
    monkeypatch.setattr(ed, "_off_page", lambda work, done: waiting.append((work, done)))
    ed.choose_parameter_set("bsm")
    ed.choose_parameter_set("petersen_2002_zele")
    for work, done in reversed(waiting):  # the later choice answers first
        done(work())
    assert ed.state.model_set_info["name"] == "petersen_2002_zele"


def test_without_a_model_open_a_choice_does_nothing(tmp_path):
    server = get_server(name=f"aquakin-ui-sets-{next(_names)}", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker())
    ed.choose_parameter_set("bsm")
    ed.use_set_values()
    assert ed._history == []


def test_a_new_bsm1_project_shows_the_benchmarks_set_with_nothing_in_its_place():
    server = get_server(name=f"aquakin-ui-sets-{next(_names)}", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=PROJECTS / "bsm1" / "flowsheet.yaml")
    ed.open_model("asm1")
    assert ed.state.model_set == "bsm"
    assert ed.state.model_set_info["temperature"] == "at 15 degC"
    assert ed.state.model_set_replaced == []


def test_the_flowsheets_own_value_is_shown_and_dropped_one_at_a_time(bsm1):
    """This BSM1 runs muA at 0.5, not the 0.8 of asm1 that the field holds (#1904)."""
    ed, _, _ = bsm1
    own = dict(_ref(ed)["parameters"])
    assert ed.state.model_own_values["muA"] == "0.5"
    assert ed.state.model_own_values.keys() == own.keys()
    ed.use_model_value("muA")
    assert _ref(ed)["parameters"] == {k: v for k, v in own.items() if k != "muA"}
    assert "muA" not in ed.state.model_own_values
    ed.use_model_value("muA")  # it has none now: no edit
    assert len(ed._history) == 1
    ed.undo()
    assert ed.state.model_own_values["muA"] == "0.5"


def test_the_models_own_value_can_be_used_in_place_of_the_sets(tmp_path):
    """The field holds asm1's muH, 6, and the plant runs the set's, 4: with nothing
    to type, a button makes 6 the flowsheet's own (#2229)."""
    path = tmp_path / "flowsheet.yaml"
    path.write_bytes((PROJECTS / "bsm1" / "flowsheet.yaml").read_bytes())
    server = get_server(name=f"aquakin-ui-sets-{next(_names)}", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=path)
    ed.use_file_value("muH")  # no model open: no edit
    ed.open_model("asm1")
    before = copy.deepcopy(ed.doc.to_spec())
    ed.use_file_value("no_such")  # not one the set gives: no edit
    assert ed.doc.to_spec() == before and ed._history == []

    ed.use_file_value("muH")
    assert _ref(ed)["parameters"] == {"muH": 6.0}
    assert ed.state.model_own_values == {"muH": "6.0"}
    assert ed.state.model_set_replaced == ["muH"]
    ed.use_file_value("muH")  # a double click: no second step to undo
    assert len(ed._history) == 1
    ed.use_file_value("muA")
    assert _ref(ed)["parameters"] == {"muH": 6.0, "muA": 0.8}
    ed.undo()
    ed.save()
    plant = aquakin.Plant.from_spec(path)
    values, index = plant.default_parameters(), plant._plant_param_index()
    assert float(values[index["asm1.muH"]]) == 6.0
    assert float(values[index["asm1.muA"]]) == 0.5  # still the set's

    ed.undo()
    assert ed.doc.to_spec() == before


def test_the_matrix_takes_the_flowsheets_own_values(bsm1):
    """A flowsheet's own yield sets the coefficients made from it, on top of a
    set's too; dropped, the model's (or the set's) is used again (#1972)."""
    ed, worker, _ = bsm1
    growth = "aerobic_growth_heterotrophs"
    assert ed.state.model_values[growth]["SS"] == "-1.493"  # -1 / 0.67
    ed._remember()
    ed.doc.model_parameters("asm1")["Y_H"] = 0.5
    ed.publish()
    assert ed.state.model_values[growth]["SS"] == "-2"
    asked = worker.count("matrix_values")
    ed.publish()  # nothing changed: the worker is not asked again
    assert worker.count("matrix_values") == asked

    ed.choose_parameter_set("petersen_2002_zele")
    published = next(s for s in aquakin.parameter_sets("asm1") if s.name == "petersen_2002_zele")
    assert ed.state.model_values[growth]["SS"] == "-2"
    ed.use_set_values()
    assert ed.state.model_values[growth]["SS"] == f"{-1 / published.values['Y_H'].value:.4g}"
    for _ in range(3):
        ed.undo()
    assert ed.state.model_values[growth]["SS"] == "-1.493"

    ed.doc.model_parameters("asm1")["no_such"] = 1.0  # as a file written by hand may say
    ed.publish()
    assert ed.state.model_values == {}
    assert "could not work out the matrix's values" in ed.state.message
