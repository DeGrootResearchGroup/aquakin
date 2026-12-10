"""New project: a template copied into a folder through the worker, then opened.

The editor answers through aquakin in this process (``InProcessWorker``), so
what a test compares with is aquakin's own :func:`aquakin.study.project_templates`
and the template's files on disk.
"""

import itertools

import pytest
from trame.app import get_server

from aquakin.study import project_templates
from aquakin_ui.app import Editor
from aquakin_ui.projects import template_item
from tests.conftest import study_project as _study_project

from .conftest import PROJECTS
from .inprocess import InProcessWorker

_names = itertools.count()


@pytest.fixture
def editor(tmp_path):
    """An editor showing a one-tank project, with a recording worker."""
    project = _study_project(tmp_path)
    server = get_server(name=f"aquakin-ui-new-project-{next(_names)}", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=project / "flowsheet.yaml")
    yield ed
    ed.worker.stop()


def test_a_template_is_listed_by_its_plant_units_models_and_studies():
    listed = [template_item(t) for t in project_templates()]
    assert listed == [
        {
            "name": "bsm1",
            "title": "BSM1",
            "subtitle": "10 units · asm1 · 2 studies: dry_weather, steady",
        },
        {
            "name": "bsm2",
            "title": "BSM2",
            "subtitle": "18 units · asm1_bsm2, adm1 · 2 studies: dry_weather, steady",
        },
    ]
    many = {"name": "x", "plant": "X", "units": 1, "models": ["m"], "studies": []}
    assert template_item(many)["subtitle"] == "1 units · m · 0 studies"
    many["studies"] = [{"name": "a"}, {"name": "b"}]
    assert template_item(many)["subtitle"] == "1 units · m · 2 studies: a, b"


def test_the_dialog_lists_aquakins_templates_asked_once(editor):
    editor.new_project_dialog()
    s = editor.state
    assert s.project_open and s.project_error == ""
    assert s.project_templates == [template_item(t) for t in project_templates()]
    assert s.project_template == "bsm1"  # the first is chosen
    s.project_open = False
    s.project_template = "bsm2"
    editor.new_project_dialog()
    assert s.project_open and s.project_template == "bsm2"
    assert editor.worker.count("project_templates") == 1


def test_create_copies_the_template_and_opens_it_with_its_studies(editor, tmp_path):
    folder = tmp_path / "my plant"
    editor.new_project_dialog()
    editor.state.project_folder = str(folder)
    editor.create_project("bsm1", f"  {folder}  ")
    s = editor.state
    assert not s.project_open and s.project_error == ""
    assert editor._opened[0] == folder / "flowsheet.yaml"
    assert s.spec_path == str(folder / "flowsheet.yaml")
    assert s.message == f"opened {folder / 'flowsheet.yaml'}"
    assert len(editor.doc.units) == 10 and "clarifier" in editor.doc.units
    assert [st["name"] for st in s.studies] == ["dry_weather", "steady"]
    assert [st["state"] for st in s.studies] == ["not run", "not run"]
    for path in ("flowsheet.yaml", "studies/steady/study.yaml"):
        assert (folder / path).read_bytes() == (PROJECTS / "bsm1" / path).read_bytes()
    sent = [fields for command, fields in editor.worker.sent if command == "new_project"]
    assert sent == [{"folder": str(folder), "template": "bsm1"}]


def test_a_folder_holding_the_templates_files_is_refused_in_the_dialog(editor, tmp_path):
    """aquakin's refusal is shown in the dialog, opened again with what was
    typed; nothing in the folder changes and the open flowsheet stays."""
    folder = tmp_path / "taken"
    folder.mkdir()
    (folder / "flowsheet.yaml").write_text("mine")
    opened = editor._opened
    editor.new_project_dialog()
    editor.state.project_folder = str(folder)
    editor.create_project("bsm1", str(folder))
    s = editor.state
    assert s.project_open and s.project_folder == str(folder)
    assert s.project_error == (
        f"{folder} already holds flowsheet.yaml: start the bsm1 project in an empty "
        f"folder, or one without these"
    )
    assert (folder / "flowsheet.yaml").read_text() == "mine"
    assert not (folder / "studies").exists() and editor._opened == opened
    # Following the advice: another folder.
    editor.create_project("bsm1", str(tmp_path / "empty"))
    assert not s.project_open and s.project_error == ""
    assert editor._opened[0] == tmp_path / "empty" / "flowsheet.yaml"


def test_unsaved_edits_are_asked_about_before_a_project_is_started(editor, tmp_path):
    folder = tmp_path / "new"
    editor.on_move([{"id": "tank", "position": {"x": 777, "y": 0}}])
    editor.new_project_dialog()
    editor.create_project("bsm2", str(folder))
    s = editor.state
    assert not s.project_open and s.unsaved_open
    assert s.unsaved_text == (
        f"Start the bsm2 project in {folder} and leave the unsaved edits of this flowsheet?"
    )
    editor.answer_unsaved("cancel")  # nothing written, the drawing kept
    assert not folder.exists() and editor.doc.units["tank"].position == {"x": 777, "y": 0}
    editor.create_project("bsm2", str(folder))
    editor.answer_unsaved("discard")
    assert editor._opened[0] == folder / "flowsheet.yaml" and len(editor.doc.units) == 18
    assert (folder / "models" / "asm1_bsm2.yaml").is_file()


def test_a_template_and_a_folder_are_needed(editor):
    editor.new_project_dialog()
    editor.create_project(None, "somewhere")
    assert editor.state.project_error == "choose a template"
    editor.create_project("bsm1", "   ")
    assert editor.state.project_error == "type the folder to start the project in"
    assert editor.state.project_open and editor.worker.count("new_project") == 0


def test_templates_the_worker_cannot_list_are_said_and_no_dialog_opens(editor):
    editor.worker.refuse["project_templates"] = "no templates today"
    editor.new_project_dialog()
    assert not editor.state.project_open
    assert editor.state.message == "could not list the project templates: no templates today"


def test_unreadable_form_edits_keep_the_dialog_closed(editor):
    """The unit form's unapplied edits are applied first, as Open does; when
    they cannot be, the unit stays selected with its error and no dialog opens."""
    editor.on_select({"nodes": ["tank"], "edges": []})
    rows = [{**r, "value": "lots"} if r["key"] == "volume" else r for r in editor.state.sel_rows]
    editor.new_project_dialog(pending=rows)
    assert not editor.state.project_open and editor.worker.count("project_templates") == 0
    assert editor.state.selected == "tank" and editor.state.sel_errors


def test_with_no_templates_the_dialog_opens_with_none_chosen(editor, monkeypatch):
    answer = editor.worker.request
    monkeypatch.setattr(
        editor.worker,
        "request",
        lambda command, **fields: (
            [] if command == "project_templates" else answer(command, **fields)
        ),
    )
    editor.new_project_dialog()
    s = editor.state
    assert s.project_open and s.project_templates == [] and s.project_template is None
    editor.create_project(s.project_template, "somewhere")
    assert s.project_error == "choose a template"
