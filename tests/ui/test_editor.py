"""The editor page, built and driven without a browser.

The BSM1 editor and ``test_studies_are_listed_run_frozen_and_copied`` talk to a
real ``aquakin serve`` worker and that test (with ``test_a_run_can_be_cancelled``)
starts real ``aquakin study run`` processes, end to end. Every other test's
subject is what the editor does, so it answers through aquakin in this process
(``InProcessWorker``, and ``InProcessRun`` through the ``in_process_runs``
fixture): no JAX import and no compile per test.
"""

import pytest
import yaml
from trame.app import get_server

import aquakin
from aquakin.plant.bsm import build_bsm1
from aquakin_ui.app import Editor
from aquakin_ui.document import edge_id
from aquakin_ui.results import fmt
from aquakin_ui.settings import Settings
from aquakin_ui.worker import WorkerError
from tests.conftest import study_project as _study_project

from .conftest import PROJECTS
from .inprocess import InProcessWorker


@pytest.fixture(scope="module")
def editor(real_worker):
    server = get_server(name="aquakin-ui-test", client_type="vue3")
    return Editor(server, worker=real_worker, path=PROJECTS / "bsm1" / "flowsheet.yaml")


def test_the_page_draws_the_flowsheet(editor):
    s = editor.state
    assert len(s.nodes) == 10 and len(s.edges) == 11
    assert {n["id"] for n in s.nodes} >= {"influent", "tank1", "clarifier"}
    tank3 = next(n for n in s.nodes if n["id"] == "tank3")
    assert tank3["data"]["label"] == "Aerobic zone 1" and tank3["data"]["icon"] == "cstr-aerated"
    assert sorted(s.products) == ["clarifier.overflow", "underflow_split.waste"]


def test_checks_come_from_aquakin(editor):
    for uid in editor.doc.units:
        assert editor._check_unit(uid) is None
    assert editor._check_plant()["ok"]
    editor.publish(checks=False)
    assert editor.state.errors == [] and editor.state.n_recycles == 2


def test_a_dropped_unit_is_built_by_aquakin_and_its_error_shown(editor):
    editor.on_dropped({"kind": "cstr", "position": {"x": 0, "y": 600}})
    uid = editor.state.selected
    assert editor._check_unit(uid) == "'volume' is required"
    editor.publish(checks=False)
    assert f"{uid}: 'volume' is required" in editor.state.errors
    editor.on_remove({"nodes": [uid], "edges": []})
    assert uid not in editor.doc.units


def test_removing_a_connected_port_asks_first(editor):
    from aquakin_ui import forms

    editor.on_select({"nodes": ["inlet_mix"], "edges": []})
    rows = forms.rows_for(editor.doc, "inlet_mix", editor.model_info)
    for r in rows:
        if r["key"] == "input_port_names":
            r["value"] = "fresh, ras"
    before = list(editor.doc.connections)
    editor.apply_properties(rows)
    assert editor.state.confirm_open
    assert editor.state.confirm_lines == [
        "tank5_split.internal_recycle -> inlet_mix.internal_recycle"
    ]
    assert editor.doc.connections == before  # nothing changed yet
    editor.cancel_apply()
    assert not editor.state.confirm_open and editor.doc.connections == before
    editor.apply_properties(rows)
    editor.confirm_apply()
    assert not editor.state.confirm_open and len(editor.doc.connections) == len(before) - 1
    assert editor.doc.ports("inlet_mix")[0] == ["fresh", "ras"]


def test_save_writes_through_aquakin_and_open_reads_it_back(tmp_path):
    """Save goes through aquakin's spec writer (an outside model file is copied
    into the project, the aquakin version recorded) and Open reads YAML 1.2."""
    import shutil

    project = tmp_path / "bsm2"
    shutil.copytree(PROJECTS / "bsm2", project)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (project / "models" / "asm1_bsm2.yaml").rename(outside / "asm1_bsm2.yaml")
    spec = (project / "flowsheet.yaml").read_text()
    (project / "flowsheet.yaml").write_text(
        spec.replace("models/asm1_bsm2.yaml", str(outside / "asm1_bsm2.yaml"))
    )
    server = get_server(name="aquakin-ui-save-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=project / "flowsheet.yaml")
    try:
        n_units = len(ed.doc.units)
        ed.save()
        assert (project / "models" / "asm1_bsm2.yaml").read_text() == (
            outside / "asm1_bsm2.yaml"
        ).read_text()
        text = (project / "flowsheet.yaml").read_text()
        assert "models/asm1_bsm2.yaml" in text and "aquakin:" in text
        assert str(outside) not in text
        ed.open(project / "flowsheet.yaml")
        assert len(ed.doc.units) == n_units
    finally:
        ed.worker.stop()


def test_studies_are_listed_run_frozen_and_copied(tmp_path, real_worker):
    """End to end: a real worker and real run processes, whose ``done`` event
    is checked whole (the shape ``InProcessRun`` copies)."""
    project = _study_project(tmp_path)
    server = get_server(name="aquakin-ui-studies-test", client_type="vue3")
    ed = Editor(server, worker=real_worker, path=project / "flowsheet.yaml")
    try:
        [study] = ed.state.studies
        assert study["name"] == "short" and study["state"] == "not run"
        assert study["kind"] == "simulate" and study["description"] == "half a day"

        events = []
        original = ed._apply_run_event
        ed._apply_run_event = lambda name, event: (events.append(event), original(name, event))
        ed.run_study("short")
        assert ed._runs["short"].wait(300)["event"] == "done"
        assert events[-1] == {
            "event": "done",
            "state": "fresh",
            "has_results": True,
            "reasons": [],
            "notes": [],
            "warnings": [],
        }
        assert ed._study("short")["state"] == "fresh" and not ed._runs

        # Running again would replace the results: the editor asks, and "copy"
        # keeps a copy before running.
        ed.run_study("short")
        assert ed.state.study_confirm_open and "Replace the results" in ed.state.study_confirm_title
        ed.answer_study("copy")
        assert "short" in ed._runs, ed.state.message
        run = ed._runs["short"]
        assert run.wait(300)["event"] == "done"
        assert {st["name"] for st in ed.state.studies} == {"short", "short_copy"}

        ed.freeze_study("short")
        assert ed._study("short")["frozen"]
        ed.unfreeze_study("short")
        assert "delete its results" in ed.state.study_confirm_title
        ed.answer_study("cancel")
        assert ed._study("short")["frozen"]
        ed.unfreeze_study("short")
        ed.answer_study("go")
        assert not ed._study("short")["frozen"] and ed._study("short")["state"] == "not run"
        assert ed._study("short_copy")["state"] == "fresh"
    finally:
        ed.stop_runs()


def test_a_run_can_be_cancelled(tmp_path):
    """A real run process, cancelled through its input."""
    project = _study_project(tmp_path)
    (project / "studies" / "short" / "study.yaml").write_text(
        "study:\n  kind: simulate\n  time: {t_span: [0, 50]}\n  streams: [tank]\n"
        "  initial_state: steady\n"
    )
    server = get_server(name="aquakin-ui-cancel-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=project / "flowsheet.yaml")
    try:
        ed.run_study("short")
        run = ed._runs["short"]
        ed.cancel_run("short")
        assert run.wait(300)["event"] == "cancelled"
        assert ed._study("short")["state"] == "cancelled"
    finally:
        ed.stop_runs()
        ed.worker.stop()


def test_simulate_saves_sets_up_runs_and_shows_the_plant(tmp_path, in_process_runs):
    project = _study_project(tmp_path)
    server = get_server(name="aquakin-ui-simulate-test", client_type="vue3")
    ed = Editor(
        server,
        worker=InProcessWorker(),
        path=project / "flowsheet.yaml",
        start_run=in_process_runs.start,
    )
    try:
        # A moved unit is an unsaved change: Simulate saves it first.
        ed.on_move([{"id": "tank", "position": {"x": 300.0, "y": 40.0}}])
        before = (project / "flowsheet.yaml").read_text()
        in_process_runs.hold()
        ed.simulate()
        assert (project / "flowsheet.yaml").read_text() != before
        study = yaml.safe_load((project / "studies" / "simulation" / "study.yaml").read_text())
        assert study["study"]["streams"] == ["tank.out"]
        assert study["study"]["observables"][0]["channels"][:3] == ["Q", "COD", "TKN"]
        assert ed.state.panel == "studies" and ed.state.simulating
        in_process_runs.release()
        assert ed._runs["simulation"].wait(300)["event"] == "done"
        assert not ed.state.simulating
        # The results open when the run finishes.
        assert ed.state.results_open and ed.state.results_mode == "steady"
        table = ed.state.results_measured
        assert table["columns"] == ["tank.out"]
        assert table["rows"][0] == {"channel": "Q", "unit": "m³/d", "values": ["2,000"]}

        # Again: nothing to save, and replacing the results asks first, unless
        # the user said not to ask again (kept as their preference).
        ed.state.results_open = False
        ed.simulate()
        assert ed.state.study_confirm_open and "Replace the results" in ed.state.study_confirm_title
        assert ed.state.study_confirm_kind == "run" and not ed.state.study_confirm_dont_ask
        ed.state.study_confirm_dont_ask = True
        ed.answer_study("cancel")  # not gone ahead: nothing is kept
        assert ed.state.ask_replace and ed.settings["ask_before_replacing"]
        ed.simulate()
        ed.state.study_confirm_dont_ask = True
        ed.answer_study("go")
        assert not ed.state.ask_replace and not Settings()["ask_before_replacing"]
        assert ed._runs["simulation"].wait(300)["event"] == "done"
        in_process_runs.hold()
        ed.simulate()  # no question now
        assert not ed.state.study_confirm_open and "simulation" in ed._runs
        in_process_runs.release()
        assert ed._runs["simulation"].wait(300)["event"] == "done"
        ed.set_ask_replace(True)  # the Studies tab's switch
        assert ed.state.ask_replace and Settings()["ask_before_replacing"]

        # A run in time shows a chart per channel; another kind lists its files.
        ed.run_study("short")
        assert ed._runs["short"].wait(300)["event"] == "done"
        ed.show_results("short")
        assert ed.state.results_mode == "time" and ed.state.results_stream == "tank"
        assert [c["channel"] for c in ed.state.results_charts] == ["Q", "SI", "SS", "XI"]
        ed.show_charts(["SNH"])
        assert "<polyline" in ed.state.results_charts[0]["svg"]
        ed.show_charts([])  # every channel unticked: nothing read, nothing drawn
        assert ed.state.results_charts == [] and ed.state.results_channels == []
    finally:
        ed.stop_runs()
        ed.worker.stop()


class _Failing:
    """The worker, failing the commands named: ``fail`` as aquakin would (a
    ``WorkerError``), ``crash`` with any other error."""

    def __init__(self):
        self.worker = InProcessWorker()
        self.fail: set[str] = set()
        self.crash: set[str] = set()

    def request(self, command, **fields):
        if command in self.fail:
            raise WorkerError(f"{command} failed", "StudyError")
        if command in self.crash:
            raise RuntimeError(f"{command} crashed")
        return self.worker.request(command, **fields)

    def stop(self):
        self.worker.stop()


def test_simulate_results_and_the_dialog_say_what_went_wrong(tmp_path, in_process_runs):
    project = _study_project(tmp_path)
    (project / "flowsheet.yaml").rename(project / "plant.yaml")
    blocked = tmp_path / "blocked"
    blocked.write_text("")  # a file where the preferences folder would be
    worker = _Failing()
    server = get_server(name="aquakin-ui-failing-test", client_type="vue3")
    ed = Editor(
        server,
        worker=worker,
        path=project / "plant.yaml",
        settings=Settings(blocked / "ui.json"),
        start_run=in_process_runs.start,
    )
    try:
        worker.fail = {"simulation_study"}
        ed.simulate()
        assert ed.state.message == "could not set up the simulation: simulation_study failed"
        worker.fail = set()
        in_process_runs.hold()
        ed.simulate()
        study = yaml.safe_load(
            (project / "studies" / "simulation_plant" / "study.yaml").read_text()
        )
        assert study["study"]["flowsheet"] == "../../plant.yaml"  # not flowsheet.yaml
        ed.state.panel = "properties"
        ed.simulate()  # already running: shows it
        assert ed.state.panel == "studies" and not ed.state.study_confirm_open
        in_process_runs.release()
        assert ed._runs["simulation_plant"].wait(300)["event"] == "done"

        ed.show_results("nope")
        ed.show_results("short")
        assert "could not read the results of short" in ed.state.message
        assert "has no results; run it first" in ed.state.message
        # Results gone stale say why, as aquakin's check of the study does.
        settings = project / "studies" / "simulation_plant" / "study.yaml"
        edited = yaml.safe_load(settings.read_text())
        edited["study"]["description"] = "edited after the run"
        settings.write_text(yaml.safe_dump(edited))
        ed.show_results("simulation_plant")
        assert ed.state.results_note == (
            "Run the study again for up-to-date results: the study's settings have changed."
        )

        ed.set_ask_replace(False)
        assert not ed.state.ask_replace and "could not save the preference" in ed.state.message
        ed.state.message = ""
        ed.set_ask_replace(False)  # no change: nothing to keep, nothing said
        assert ed.state.message == ""

        # A Fisher study's results are shown as tables.
        fisher = project / "studies" / "design"
        (fisher / "results").mkdir(parents=True)
        (fisher / "study.yaml").write_text(
            "study: {kind: fisher, free: [asm1.muH], observables: [{stream: tank}], "
            "t_obs: [1.0], sigma: 1.0}\n"
        )
        (fisher / "results" / "fisher.csv").write_text(",asm1.muH\nasm1.muH,4.0\n")
        (fisher / "results" / "summary.yaml").write_text(
            "values: {asm1.muH: 6.0}\nstd: {asm1.muH: 0.5}\ncriteria: {D: 1.386}\n"
        )
        ed.state.studies = [
            *ed.state.studies,
            {"name": "design", "path": str(fisher), "state": "fresh"},
        ]
        ed.show_results("design")
        assert ed.state.results_mode == "analysis"
        assert ed.state.results_files == ["fisher.csv", "summary.yaml"]
        assert ed.state.results_tables[0]["rows"] == [["asm1.muH", "6.000", "0.5000"]]

        worker.fail = {"study_form"}
        ed.new_study()
        assert ed.state.message.startswith("could not read the study settings")
        worker.fail = {"plant_choices"}  # the plant does not build: the drawn ports
        ed.new_study()
        assert ed.state.study_dialog_open and "tank.out" in ed.state.study_choices["streams"]
        assert ed.state.study_choices["units"] == ["tank"]  # the drawn units
        worker.fail, worker.crash = set(), {"plant_choices"}
        ed.new_study()
        assert ed.state.study_choices == {
            "streams": [],
            "parameters": [],
            "channels": {},
            "units": [],
        }
        ed.edit_study("nope")
        worker.fail = {"read_study"}
        ed.edit_study("short")
        assert ed.state.message.startswith("could not read study short")
    finally:
        ed.stop_runs()
        ed.worker.stop()


def test_studies_follow_the_spec_that_is_open(tmp_path, in_process_runs):
    project = _study_project(tmp_path)
    (project / "second.yaml").write_text((project / "flowsheet.yaml").read_text())
    server = get_server(name="aquakin-ui-follow-test", client_type="vue3")
    ed = Editor(
        server,
        worker=InProcessWorker(),
        path=project / "flowsheet.yaml",
        start_run=in_process_runs.start,
    )

    def settings(name):
        return yaml.safe_load((project / "studies" / name / "study.yaml").read_text())["study"]

    try:
        ed.set_ask_replace(False)
        ed.simulate()
        assert "flowsheet" not in settings("simulation")
        assert ed._runs["simulation"].wait(300)["event"] == "done"
        # A simulation pointed at another file of the folder is pointed back.
        study = settings("simulation")
        (project / "studies" / "simulation" / "study.yaml").write_text(
            yaml.safe_dump({"study": {**study, "flowsheet": "../../second.yaml"}})
        )
        ed.simulate()
        assert "flowsheet" not in settings("simulation")
        assert ed._runs["simulation"].wait(300)["event"] == "done"

        # Another spec in the folder has its own simulation and its own studies.
        ed.open(project / "second.yaml")
        ed.simulate()
        assert settings("simulation_second")["flowsheet"] == "../../second.yaml"
        assert ed._runs["simulation_second"].wait(300)["event"] == "done"
        ed.freeze_study("simulation_second")
        ed.simulate()
        assert "simulation_second is frozen" in ed.state.message and not ed._runs

        ed.new_study()
        ed.save_study_dialog("fit", "simulate", {**ed.state.study_draft, "streams": ["tank.out"]})
        assert settings("fit")["flowsheet"] == "../../second.yaml"
        ed.edit_study("fit")
        ed.save_study_dialog("fit", "simulate", {**ed.state.study_draft, "description": "kept"})
        assert settings("fit") == {
            "kind": "simulate",
            "flowsheet": "../../second.yaml",
            "description": "kept",
            "streams": ["tank.out"],
        }
    finally:
        ed.stop_runs()
        ed.worker.stop()


def test_a_reactor_study_is_listed_but_not_edited_or_simulated(tmp_path):
    """The dialog shows a flowsheet study's fields, so it does not open on a study
    of a batch reactor (saving would drop the reactor); nor does Simulate run one
    that has the simulation's name."""
    project = _study_project(tmp_path)
    reactor = (
        "study:\n  kind: fisher\n  reactor: {model: asm1}\n"
        "  experiments: [{initial: {SNH: 20.0}}]\n  observed: [SNH]\n"
        "  free: [asm1.muA]\n  t_obs: [0.5]\n  sigma: 0.1\n"
    )
    for name in ("batch", "simulation"):
        (project / "studies" / name).mkdir()
        (project / "studies" / name / "study.yaml").write_text(reactor)
    server = get_server(name="aquakin-ui-reactor-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=project / "flowsheet.yaml")
    try:
        ed.refresh_studies()
        batch = ed._study("batch")
        assert batch["reactor"] == "asm1" and batch["flowsheet"] is None
        ed.edit_study("batch")
        assert ed.state.message == "batch studies a reactor: edit its study.yaml to change it"
        assert not ed.state.study_dialog_open
        ed.simulate()
        assert ed.state.message == (
            "could not set up the simulation: study simulation studies a reactor, not the "
            "flowsheet"
        )
        assert not ed._runs
    finally:
        ed.stop_runs()
        ed.worker.stop()


def test_save_refuses_a_file_changed_on_disk(tmp_path):
    project = _study_project(tmp_path)
    server = get_server(name="aquakin-ui-guard-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=project / "flowsheet.yaml")
    try:
        spec = project / "flowsheet.yaml"
        spec.write_text(spec.read_text() + "\n# edited elsewhere\n")
        ed.save()
        assert "has changed on disk" in ed.state.message
        assert spec.read_text().endswith("# edited elsewhere\n")
        ed.state.spec_path = str(project / "other.yaml")
        ed.save()
        assert (project / "other.yaml").exists()
        ed.state.spec_path = str(spec)
        ed.save()
        assert "already exists" in ed.state.message
    finally:
        ed.worker.stop()


def test_a_file_the_save_dialog_chose_is_replaced(tmp_path):
    """The window's Save dialog asked whether to replace an existing file, so
    the path it hands Save is written over, where the same path typed in the
    toolbar is refused; a file changed on disk is replaced too, as confirmed."""
    project = _study_project(tmp_path)
    server = get_server(name="aquakin-ui-replace-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=project / "flowsheet.yaml")
    try:
        other = project / "other.yaml"
        other.write_text("# someone's notes\n")
        ed.state.spec_path = str(other)
        ed.save_button()
        assert "already exists" in ed.state.message
        assert other.read_text() == "# someone's notes\n"
        ed.save_button(None, str(other))
        assert ed.state.message == f"saved {other}"
        assert "units:" in other.read_text() and ed.state.spec_path == str(other)
        other.write_text(other.read_text() + "\n# edited elsewhere\n")
        ed.save_button(None, str(other))
        assert not other.read_text().endswith("# edited elsewhere\n")
    finally:
        ed.worker.stop()


def test_a_study_is_set_up_and_edited_in_the_dialog(tmp_path):
    project = _study_project(tmp_path)
    server = get_server(name="aquakin-ui-study-dialog-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=project / "flowsheet.yaml")
    try:
        ed.new_study()
        s = ed.state
        assert s.study_dialog_open and s.study_kind == "simulate" and not s.study_editing
        assert "tank.out" in s.study_choices["streams"]
        assert "asm1.muH" in s.study_choices["parameters"]
        assert "TN" in s.study_choices["channels"]["tank.out"]

        # Switching kinds keeps what both kinds have.
        draft = dict(s.study_draft, description="Ammonia design")
        ed.set_study_kind("fisher", draft)
        assert s.study_draft["description"] == "Ammonia design"
        names = [f["name"] for f in s.study_fields]
        assert names[:3] == ["description", "parameters", "initial_state"]

        draft = dict(s.study_draft)
        draft["free"] = ["asm1.muH"]
        draft["observables"] = [{"stream": "tank.out", "channels": ["SNH"], "measures": {}}]
        draft["t_obs"] = {"mode": "list", "start": "", "stop": "", "num": "", "list": "0.1, 0.2"}
        draft["sigma"] = "lots"
        ed.save_study_dialog("design", "fisher", draft)
        assert s.study_dialog_open and "Measurement error: 'lots' is not a number" in s.study_error
        ed.save_study_dialog("design", "fisher", {**draft, "sigma": ""})
        assert s.study_error == "Still needed: Measurement error."
        ed.save_study_dialog("", "fisher", {**draft, "sigma": "0.1"})
        assert s.study_error == "Give the study a name."
        ed.save_study_dialog("design", "fisher", {**draft, "sigma": "0.1"})
        assert not s.study_dialog_open
        written = yaml.safe_load((project / "studies" / "design" / "study.yaml").read_text())
        assert written["study"] == {
            "kind": "fisher",
            "description": "Ammonia design",
            "free": ["asm1.muH"],
            "observables": [{"stream": "tank.out", "channels": ["SNH"]}],
            "t_obs": [0.1, 0.2],
            "sigma": 0.1,
        }
        assert {st["name"] for st in s.studies} == {"short", "design"}

        # Editing opens the study's settings; a name already taken is refused.
        ed.edit_study("design")
        assert s.study_editing.endswith("design") and s.study_draft["sigma"] == "0.1"
        ed.save_study_dialog("design", "fisher", {**s.study_draft, "sigma": "0.2"})
        assert (
            yaml.safe_load((project / "studies" / "design" / "study.yaml").read_text())["study"][
                "sigma"
            ]
            == 0.2
        )
        ed.new_study()
        ed.save_study_dialog("design", "simulate", {**s.study_draft, "streams": ["tank.out"]})
        assert s.study_error.startswith("a study named design already exists")
    finally:
        ed.worker.stop()


def _rows_with(ed, key, value):
    rows = [dict(r) for r in ed.state.sel_rows]
    next(r for r in rows if r["key"] == key)["value"] = value
    return rows


def test_edits_can_be_undone_and_unapplied_form_edits_are_not_lost(tmp_path):
    project = _study_project(tmp_path)
    server = get_server(name="aquakin-ui-undo-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=project / "flowsheet.yaml")
    try:
        assert not ed.state.can_undo
        ed.on_remove({"nodes": ["tank"], "edges": []})
        assert "tank" not in ed.doc.units and "Undo brings it back" in ed.state.message
        ed.undo()
        assert "tank" in ed.doc.units and ed.doc.connections and not ed.state.can_undo
        ed.undo()  # nothing left: nothing happens
        [wire] = ed.doc.connections
        ed.on_remove({"nodes": [], "edges": [edge_id(wire)]})
        ed.on_connect(
            {"source": wire[0], "sourceHandle": wire[1], "target": wire[2], "targetHandle": wire[3]}
        )
        assert ed.doc.connections == [wire]
        ed.undo()
        assert ed.doc.connections == []
        ed.undo()
        assert ed.doc.connections == [wire] and not ed.state.can_undo
        ed.state.selected = None
        assert ed.apply_properties([]) is False
        ed.answer_study("cancel")  # no question asked: nothing to do

        # A refused wire is no edit; a move and an Apply are.
        ed.on_connect(
            {"source": "tank", "sourceHandle": "out", "target": "tank", "targetHandle": "in"}
        )
        assert not ed.state.can_undo
        ed.on_move([{"id": "tank", "position": {"x": 999, "y": 0}}])
        ed.on_select({"nodes": ["tank"], "edges": []})
        assert not ed.state.sel_dirty
        assert ed.apply_properties(_rows_with(ed, "volume", "1500"))
        ed.undo()
        assert ed.doc.units["tank"].settings["volume"] == 1000.0
        ed.undo()
        assert ed.doc.units["tank"].position["x"] != 999

        # Selecting another unit applies the form's unapplied edits first; edits
        # that cannot be read keep the unit selected (nothing typed is lost).
        ed.on_select({"nodes": ["tank"], "edges": []})
        ed.on_select({"nodes": ["feed"], "edges": []}, _rows_with(ed, "volume", "1200"))
        assert ed.doc.units["tank"].settings["volume"] == 1200.0
        assert ed.state.selected == "feed"
        ed.on_select({"nodes": ["tank"], "edges": []})
        ed.on_select({"nodes": ["feed"], "edges": []}, _rows_with(ed, "volume", "big"))
        assert ed.state.selected == "tank"
        assert ed.state.message == "tank: Volume: 'big' is not a number"

        # Cancel in the remove-connections question sends the unit's rows again.
        ed.state.flush()
        ed.on_select({"nodes": ["feed"], "edges": []})
        ed.state.flush()
        before = ed.state.sel_rows
        ed.cancel_apply()
        assert ed.state.sel_rows != before and ed.state.sel_rows[1:] == before[1:]

        # Opening another file loses the history.
        ed.on_move([{"id": "tank", "position": {"x": 5, "y": 5}}])
        ed.state.spec_path = str(project / "flowsheet.yaml")
        ed.request_open()
        assert ed.state.unsaved_open and ed.state.unsaved_can_save
        ed.answer_unsaved("discard")
        assert not ed.state.can_undo and ed.doc.units["tank"].position["x"] != 5
    finally:
        ed.worker.stop()


def test_unsaved_edits_are_saved_or_kept_before_open_and_run(tmp_path, in_process_runs):
    project = _study_project(tmp_path)
    (project / "other.yaml").write_text((project / "flowsheet.yaml").read_text())
    server = get_server(name="aquakin-ui-unsaved-test", client_type="vue3")
    ed = Editor(
        server,
        worker=InProcessWorker(),
        path=project / "flowsheet.yaml",
        start_run=in_process_runs.start,
    )
    try:
        ed.state.spec_path = str(project / "other.yaml")
        ed.request_open()  # nothing unsaved: opens at once
        assert not ed.state.unsaved_open and ed._opened[0] == project / "other.yaml"

        ed.on_move([{"id": "tank", "position": {"x": 777, "y": 0}}])
        ed.state.spec_path = str(project / "flowsheet.yaml")
        ed.request_open()
        assert ed.state.unsaved_open and "leave the unsaved edits" in ed.state.unsaved_text
        ed.answer_unsaved("cancel")
        assert ed._opened[0] == project / "other.yaml"
        ed.request_open()
        ed.answer_unsaved("save")  # saved to other.yaml, then flowsheet.yaml opened
        assert "777" in (project / "other.yaml").read_text()
        assert ed._opened[0] == project / "flowsheet.yaml"

        # Run brings the file up to the drawing before a live study runs it.
        ed.refresh_studies()
        ed.on_move([{"id": "tank", "position": {"x": 555, "y": 0}}])
        ed.run_study("short")
        assert "555" in (project / "flowsheet.yaml").read_text()
        assert ed._runs["short"].wait(300)["event"] == "done"

        # A replace question answered Cancel does not leave results to pop up later.
        ed._show_when_done.add("short")
        ed.run_study("short")
        ed.answer_study("cancel")
        assert "short" not in ed._show_when_done
        # Results just run are not called stale by an older listing: where the
        # study stands comes with its results.
        ed.state.studies = [{**st, "state": "stale"} for st in ed.state.studies]
        ed.show_results("short")
        assert ed.state.results_note == ""
        working = ed.worker
        ed.worker = _Failing()  # the series cannot be read: said, not drawn
        ed.worker.fail = {"study_charts"}
        ed.show_charts(["SNH"])
        assert "could not read the series of tank: study_charts failed" in ed.state.message
        ed.worker.stop()
        ed.worker = working
        ed.state.spec_path = "  "
        ed.request_open()
        assert ed.state.message == "type the path of a flowsheet file to open"
    finally:
        ed.stop_runs()
        ed.worker.stop()


def test_a_sweep_in_time_shows_its_comparison_its_figures_and_a_stream_across_its_runs(
    tmp_path, in_process_runs
):
    """A scenarios study's view: the comparison turned on its side (a column
    per run), the sweep's figure charts as the worker drew them, and a stream's
    channels charted with a line per run, chosen as a simulation's are."""
    project = _study_project(tmp_path)
    spec = yaml.safe_load((project / "flowsheet.yaml").read_text())
    spec["streams"] = {"effluent": "tank.out"}
    (project / "flowsheet.yaml").write_text(yaml.safe_dump(spec))
    folder = project / "studies" / "sweep"
    folder.mkdir()
    (folder / "study.yaml").write_text(
        "study:\n  kind: scenarios\n  sweep: {asm1.muH: [4.0, 6.0]}\n"
        "  time: {t_span: [0, 0.5], t_eval: {start: 0, stop: 0.5, num: 3}}\n"
        "  streams: [effluent]\n"
    )
    server = get_server(name="aquakin-ui-scenarios-test", client_type="vue3")
    ed = Editor(
        server,
        worker=InProcessWorker(),
        path=project / "flowsheet.yaml",
        start_run=in_process_runs.start,
    )
    try:
        ed.refresh_studies()
        ed.run_study("sweep")
        assert ed._runs["sweep"].wait(300)["event"] == "done"
        ed.show_results("sweep")
        s = ed.state
        assert s.results_mode == "analysis"
        results = ed.worker.request("study_results", path=str(folder))
        comparison = results["comparison"]
        table = next(t for t in s.results_tables if t["title"] == "Comparison")
        assert table["columns"] == ["figure", "unit", "4.0", "6.0"]
        rows = {row[0]: row[1:] for row in table["rows"]}
        assert rows["asm1.muH"] == ["", "4.000", "6.000"]
        tn = rows["effluent.TN"]
        assert tn[0] == results["units"]["effluent.TN"]
        assert tn[1:] == [fmt(comparison[n]["effluent.TN"]) for n in ("4.0", "6.0")]
        # The figures charted against muH are the effluent means, drawn by the worker.
        charted = [c["channel"] for c in s.results_view_charts]
        assert charted == [c for c in rows if c.startswith("effluent.") and ".load" not in c]
        assert all("<svg" in c["svg"] for c in s.results_view_charts)
        # Across the runs: the stream saved, its channels, a line per run.
        # The influent is saved too (boundaries, on by default).
        assert s.results_stream_choices == ["effluent", "feed"] and s.results_stream == "effluent"
        assert s.results_channels and s.results_channels == s.results_channel_choices[:4]
        ed.show_charts(["SNH"])
        ((chart,),) = [s.results_charts]
        assert chart["channel"] == "SNH" and chart["svg"].count("<polyline") == 2
    finally:
        ed.stop_runs()
        ed.worker.stop()


def test_a_flowsheet_without_a_file_asks_where_to_keep_it(tmp_path):
    server = get_server(name="aquakin-ui-nofile-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker())
    try:
        assert ed.state.spec_path == "" and not ed._unsaved()
        ed.refresh_studies()
        assert ed.state.studies == []
        ed.on_dropped({"kind": "cstr", "position": {"x": 0, "y": 0}})
        assert ed._unsaved()
        ed.simulate()
        assert "the flowsheet has no file yet" in ed.state.message
        ed.save()
        assert "type where to keep the flowsheet" in ed.state.message
        ed.new_study()
        assert "save the flowsheet first" in ed.state.message and not ed.state.study_dialog_open
        ed.request_open()  # nothing typed: nothing to open, and nothing asked
        assert not ed.state.unsaved_open
        ed.state.spec_path = str(tmp_path / "new" / "plant.yaml")
        ed.request_open()  # unsaved edits and no file of their own: only Discard
        assert ed.state.unsaved_open and not ed.state.unsaved_can_save
        ed.answer_unsaved("cancel")
        # "Save first" is not offered; a "save" answer anyway saves nowhere and opens nothing.
        ed.request_open()
        ed.answer_unsaved("save")
        assert "this flowsheet has no file yet" in ed.state.message
        assert not ed.state.unsaved_open and ed._unsaved()
        assert not (tmp_path / "new" / "plant.yaml").exists()
    finally:
        ed.worker.stop()


def test_a_plant_with_a_required_setting_missing_is_not_run(tmp_path, in_process_runs):
    """Checks reports a new splitter's missing split; Simulate and Run say so and
    run nothing, and saving does not fill the split in."""
    project = _study_project(tmp_path)
    server = get_server(name="aquakin-ui-missing-test", client_type="vue3")
    ed = Editor(
        server,
        worker=InProcessWorker(),
        path=project / "flowsheet.yaml",
        start_run=in_process_runs.start,
    )
    missing = "units.splitter1: 'output_port_ratios' is required"
    try:
        before = (project / "flowsheet.yaml").read_text()
        ed.on_dropped({"kind": "splitter", "position": {"x": 0, "y": 0}})
        assert ed._check_plant()["error"] == missing  # as the Checks tab says
        assert ed._check_unit("splitter1") is None  # the unit alone builds, but its form says:
        assert ed.unit_status("splitter1") == ("error", "'output_port_ratios' is required")
        ed.refresh_selection()
        row = next(r for r in ed.state.sel_rows if r["key"] == "output_port_ratios")
        assert row["label"] == "Output port ratios *"
        assert row["placeholder"] == "required, such as out1: 0.5, out2: 0.5"
        ed.simulate()
        assert ed.state.message == (
            f"simulation was not run, as the plant does not build: {missing}"
        )
        ed.run_study("short")
        assert ed.state.message == f"short was not run, as the plant does not build: {missing}"
        assert not ed._runs and not (project / "studies" / "simulation").exists()
        assert (project / "flowsheet.yaml").read_text() == before

        ed.save()
        assert "output_port_ratios" not in ed.doc.units["splitter1"].settings
        assert ed.doc.ports("splitter1") == (["in"], ["out1", "out2"])  # still drawn
        assert ed._check_plant()["error"] == missing
        ed.simulate()
        assert missing in ed.state.message and not ed._runs
        rows = _rows_with(ed, "output_port_ratios", "out1: 0.3, out2: 0.7")
        ed.apply_properties(rows)
        assert ed._check_unit("splitter1") is None
        assert ed.unit_status("splitter1") == ("ok", None)

        # A unit that does not build is refused too, until it does.
        ed.on_remove({"nodes": ["splitter1"], "edges": []})
        tank = dict(ed.doc.units["tank"].settings)
        ed.doc.apply("tank", {**tank, "volume": None}, None)
        assert "'volume' is required" in ed._check_unit("tank")
        ed.run_study("short")
        assert "'volume' is required" in ed.state.message and not ed._runs
        ed.doc.apply("tank", tank, None)
        ed.run_study("short")  # the error is of the settings before
        assert ed._runs["short"].wait(300)["event"] == "done"

        # A frozen study runs its own snapshot, whatever the drawing lacks.
        ed.set_ask_replace(False)
        ed.freeze_study("short")
        ed.on_dropped({"kind": "splitter", "position": {"x": 0, "y": 0}})
        assert ed._check_plant()["error"] == missing
        ed.run_study("short")
        assert ed._runs["short"].wait(300)["event"] == "done"
    finally:
        ed.stop_runs()
        ed.worker.stop()


def test_tanks_moved_to_a_model_that_needs_a_ph_build(tmp_path):
    """The one whose form chose the model, and those that follow it; back again too."""
    tank = {"kind": "cstr", "model": "asm1", "volume": 500.0, "conditions": {"T": 288.15}}
    spec = {"format": 2, "name": "p", "options": {"time_unit": "d"},
            "models": {"asm1": {"source": "shipped"}},
            "units": {"one": tank, "two": tank}, "connections": ["one.out -> two.in"]}
    path = tmp_path / "flowsheet.yaml"
    path.write_text(yaml.safe_dump(spec))
    server = get_server(name="aquakin-ui-moved-conditions-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=path)
    try:
        for old, new in (("asm1", "asmn_n2o"), ("asmn_n2o", "asm1")):
            ed.on_select({"nodes": ["one"], "edges": []})
            rows = ed.state.sel_rows
            ed.reshape_form(rows, next(i for i, r in enumerate(rows) if r["key"] == "model"), new)
            ed.use_model(old, new)
            for unit in ("one", "two"):
                assert ed.doc.units[unit].settings["model"] == new
                assert ed.doc.units[unit].settings["conditions"]["T"] == 288.15
                assert ed._check_unit(unit) is None
    finally:
        ed.worker.stop()


def test_toolbar_actions_apply_the_forms_edits_and_aeration_suits_the_model(
    tmp_path, in_process_runs
):
    project = _study_project(tmp_path)
    server = get_server(name="aquakin-ui-pending-test", client_type="vue3")
    ed = Editor(
        server,
        worker=InProcessWorker(),
        path=project / "flowsheet.yaml",
        start_run=in_process_runs.start,
    )
    try:
        ed.on_select({"nodes": ["tank"], "edges": []})
        ed.save_button(_rows_with(ed, "volume", "1300"))
        assert "volume: 1300.0" in (project / "flowsheet.yaml").read_text()
        ed.save_button(_rows_with(ed, "volume", "lots"))  # not applied, not saved
        assert "Volume: 'lots'" in ed.state.message
        ed.request_open(_rows_with(ed, "volume", "lots"))
        assert not ed.state.unsaved_open
        ed.simulate(_rows_with(ed, "volume", "lots"))
        assert not ed._runs
        ed.run_study("short", _rows_with(ed, "volume", "1350"))
        assert ed.doc.units["tank"].settings["volume"] == 1350.0
        assert "volume: 1350.0" in (project / "flowsheet.yaml").read_text()  # saved first
        assert ed._runs["short"].wait(300)["event"] == "done"

        # Switching on aeration in an ASM3 tank aerates ASM3's oxygen at once.
        rows = ed.state.sel_rows
        ed.reshape_form(rows, next(i for i, r in enumerate(rows) if r["key"] == "model"), "asm3")
        rows = ed.state.sel_rows
        i = next(i for i, r in enumerate(rows) if r["key"] == "aeration.mode")
        ed.reshape_form(rows, i, "kla")
        assert ed.doc.units["tank"].settings["aeration"]["species"] == "SO2"
    finally:
        ed.stop_runs()
        ed.worker.stop()


def test_the_form_marks_the_bad_field_and_new_units_suit_the_model(tmp_path):
    project = _study_project(tmp_path)
    server = get_server(name="aquakin-ui-usability-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=project / "flowsheet.yaml")
    try:
        ed.state.panel = "studies"
        ed.on_select({"nodes": ["tank"], "edges": []})
        assert ed.state.panel == "properties"  # its form, from whichever tab was open
        assert not ed.apply_properties(_rows_with(ed, "volume", "big"))
        assert ed.state.sel_errors == {"volume": "'big' is not a number"}
        assert ed.apply_properties(_rows_with(ed, "volume", "900"))
        assert ed.state.sel_errors == {}

        # A new MBR settles the model's particulates, not none.
        ed.on_dropped({"kind": "mbr", "position": {"x": 0, "y": 300}})
        settling = ed.doc.units[ed.state.selected].settings["particulate_species"]
        assert settling and all(s.startswith("X") for s in settling)

        kinds = {k["kind"]: k for group in ed.state.palette for k in group["kinds"]}
        # Every required setting of every kind has a form (an SBR's phases too).
        assert not any(k["python"] for k in kinds.values())
    finally:
        ed.worker.stop()


def test_an_influent_pattern_is_typed_into_the_form_and_saved_as_text(tmp_path):
    """A feed that follows a schedule is written in the unit form as an
    expression of time; it reaches the spec as the text that was typed, with no
    table file written beside it."""
    import yaml

    project = _study_project(tmp_path)
    server = get_server(name="aquakin-ui-influent-expression-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=project / "flowsheet.yaml")
    try:
        ed.on_select({"nodes": ["feed"], "edges": []}, None)
        rows = {r["key"]: r for r in ed.state.sel_rows}
        # The flow is an ordinary editable field, not one the form refuses.
        assert rows["Q"]["widget"] != "readonly"
        assert rows["Q"]["value"] == "2000"

        edited = _rows_with(ed, "Q", "2000 + 500*sin(2*pi*t)")
        composition = next(r for r in edited if r["key"] == "composition")
        # One field per species of the feed's model, typed into like the page does.
        assert composition["widget"] == "species_table"
        for entry in composition["value"]:
            entry["value"] = {"SS": "60", "SNH": "30 + 10*sin(2*pi*t)"}.get(entry["species"], "")
        assert ed.apply_properties(edited)

        ed.save()
        doc = yaml.safe_load((project / "flowsheet.yaml").read_text())
        feed = doc["units"]["feed"]
        assert feed["Q"] == "2000 + 500*sin(2*pi*t)"
        assert feed["composition"]["SNH"] == "30 + 10*sin(2*pi*t)"
        assert feed["composition"]["SS"] == 60.0  # a constant stays a number
        assert not (project / "data").exists()

        # And aquakin builds the pattern back from what the editor wrote.
        from aquakin.plant import InfluentExpression, Plant

        rebuilt = Plant.from_spec(project / "flowsheet.yaml")
        feed_back = rebuilt.influents["feed"]
        assert isinstance(feed_back, InfluentExpression)
        assert float(feed_back.at(0.25).Q) == 2500.0
    finally:
        ed.worker.stop()


def test_an_unreadable_influent_pattern_is_refused_by_the_form(tmp_path):
    """aquakin_ui cannot read an expression itself, so the refusal comes from
    aquakin -- but it still has to reach the field rather than the first solve."""
    project = _study_project(tmp_path)
    server = get_server(name="aquakin-ui-influent-expression-bad-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=project / "flowsheet.yaml")
    try:
        ed.on_select({"nodes": ["feed"], "edges": []}, None)
        ed.apply_properties(_rows_with(ed, "Q", "2000 + wobble(t)"))
        problem = ed._check_unit("feed")
        assert problem is not None
        assert "wobble" in problem and "'Q'" in problem
    finally:
        ed.worker.stop()


def test_a_channel_of_your_own_is_written_from_the_study_dialog(tmp_path):
    """The channels combobox takes free text, so a measure expression reaches
    aquakin as a plain channel; an unreadable one is refused with its reason
    beside the buttons, before anything is written."""
    project = _study_project(tmp_path)
    server = get_server(name="aquakin-ui-measure-expression-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=project / "flowsheet.yaml")
    try:
        ed.new_study()
        s = ed.state
        draft = dict(s.study_draft)
        draft["streams"] = ["tank.out"]
        draft["observables"] = [
            {
                "stream": "tank.out",
                "channels": ["SNH", "BOD5 = 0.65*[SS] + 0.65*[XS]"],
                "measures": {},
            }
        ]

        # An expression that cannot be read never reaches the file.
        bad = [{**draft["observables"][0], "channels": ["x = [SS]*[XS]"]}]
        ed.save_study_dialog("custom", "simulate", {**draft, "observables": bad})
        assert s.study_dialog_open
        assert "cannot multiply two measured quantities" in s.study_error
        assert not (project / "studies" / "custom").exists()

        ed.save_study_dialog("custom", "simulate", draft)
        assert not s.study_dialog_open
        written = yaml.safe_load((project / "studies" / "custom" / "study.yaml").read_text())
        assert written["study"]["observables"] == [
            {"stream": "tank.out", "channels": ["SNH", "BOD5 = 0.65*[SS] + 0.65*[XS]"]}
        ]

        # It reopens as typed (the dialog shows the expression, not a resolved
        # measure), on a dialog cleared of the earlier refusal.
        ed.edit_study("custom")
        assert not s.study_error
        assert s.study_draft["observables"][0]["channels"] == [
            "SNH",
            "BOD5 = 0.65*[SS] + 0.65*[XS]",
        ]
    finally:
        ed.worker.stop()


def test_the_plants_findings_reach_the_checks_tab(tmp_path):
    """The whole plant's check reaches the page split by severity: a unit
    finding marked an error joins the errors, the other findings and the
    reply's own warnings are the warnings; a plant that did not build gives its
    reason alone. A plant with an activated-sludge tank and no named effluent
    or wastage stream is warned about, from aquakin's own reply."""
    project = _study_project(tmp_path)
    server = get_server(name="aquakin-ui-findings-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=project / "flowsheet.yaml")
    try:
        assert ed._check_unit("tank") is None
        assert ed._check_plant()["ok"]
        ed.publish(checks=False)
        assert ed.state.errors == []
        assert [w.split(":")[0] for w in ed.state.check_warnings] == [
            "no stream is named 'effluent'",
            "no stream is named 'wastage'",
        ]
        reply = {
            "ok": True,
            "unit_issues": [
                {"severity": "error", "where": "tank -> clarifier", "detail": "units disagree"},
                {"severity": "warning", "where": "model 'm'", "detail": "no time unit"},
            ],
            "warnings": ["no stream is named 'effluent'"],
        }
        assert ed.plant_findings(reply) == (
            ["tank -> clarifier: units disagree"],
            ["model 'm': no time unit", "no stream is named 'effluent'"],
        )
        assert ed.plant_findings({"ok": False, "error": "no unit"}) == (["plant: no unit"], [])
        assert ed.plant_findings(None) == ([], [])
    finally:
        ed.worker.stop()


def test_the_checks_tab_says_that_bsm1_reads_its_constants_at_the_wrong_temperature(tmp_path):
    """A BSM1 flowsheet saved from plain ``asm1``, whose influent has a temperature:
    the user reads it before a run (#1960), not only with the run's results."""
    model = aquakin.load_model("asm1")
    plant = build_bsm1(model, use_takacs=False)
    plant.add_influent("feed", model.influent({"SS": 69.5, "SNH": 31.56, "SALK": 7.0}, Q=18446.0, T=288.15))
    plant.to_spec(tmp_path / "flowsheet.yaml")
    server = get_server(name="aquakin-ui-temperature-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=tmp_path / "flowsheet.yaml")
    try:
        assert ed._check_plant()["ok"]
        ed.publish(checks=False)
        (found,) = [w for w in ed.state.check_warnings if "carries a temperature" in w]
        assert "hold at 15 °C, but model 'asm1' reads them as values at 20 °C" in found
        assert not any("temperature" in e for e in ed.state.errors)
    finally:
        ed.worker.stop()


def test_errors_reach_the_page_without_class_names_and_simulate_reports_a_broken_study(
    tmp_path,
):
    """The worker sends an error's message and its class apart, so what the page
    shows is the message alone; a Simulate study whose study.yaml cannot be read
    is reported with the reason aquakin gives, and a frozen study without
    results is unfrozen without asking (there is nothing to delete)."""
    project = _study_project(tmp_path)
    worker = _Failing()
    worker.fail = {"check_spec", "check_unit"}
    server = get_server(name="aquakin-ui-plain-errors-test", client_type="vue3")
    ed = Editor(server, worker=worker, path=project / "flowsheet.yaml")
    try:
        assert ed._check_unit("tank") == "check_unit failed"
        assert ed._check_plant() == {"ok": False, "error": "check_spec failed"}
        ed.publish(checks=False)
        assert ed.state.errors == ["tank: check_unit failed"]  # a unit's error first
        worker.fail = set()
        ed._unit_checks.clear()
        assert ed._check_unit("tank") is None
        ed.publish(checks=False)
        assert ed.state.errors == ["plant: check_spec failed"]

        worker.fail = {"write_spec"}
        ed.save(path=project / "flowsheet.yaml")
        assert ed.state.message == f"could not save {project / 'flowsheet.yaml'}: write_spec failed"
        worker.fail = set()

        missing = tmp_path / "nowhere.yaml"
        ed.state.spec_path = str(missing)
        ed.request_open()
        assert ed.state.message.startswith(f"could not open {missing}: ")
        assert "No such file" in ed.state.message and "Error" not in ed.state.message

        ed.refresh_studies()
        ed.freeze_study("short")
        assert ed._study("short") == {**ed._study("short"), "frozen": True, "has_results": False}
        ed.unfreeze_study("short")
        assert not ed.state.study_confirm_open and not ed._study("short")["frozen"]

        broken = project / "studies" / "simulation"
        broken.mkdir()
        (broken / "study.yaml").write_text("study: {kind: survey}\n")
        ed.simulate()
        assert ed.state.message.startswith("could not set up the simulation: ")
        assert "kind: Input should be 'simulate'" in ed.state.message
        assert "ValidationError" not in ed.state.message and "simulation" not in ed._runs
    finally:
        ed.stop_runs()
        ed.worker.stop()


def test_a_posterior_study_from_the_dialog_names_no_flowsheet(tmp_path):
    """A posterior study runs on its calibrate study's plant: the dialog does not
    give it the open spec, which aquakin would refuse, while other kinds get it."""
    project = _study_project(tmp_path)
    (project / "second.yaml").write_text((project / "flowsheet.yaml").read_text())
    server = get_server(name="aquakin-ui-posterior-dialog-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=project / "second.yaml")
    try:
        ed.new_study()
        # A design studies only a batch reactor, which the dialog cannot set up.
        offered = {k["value"] for k in ed.state.study_kinds}
        assert "posterior" in offered and "simulate" in offered and "design" not in offered
        ed.save_study_dialog("post", "posterior", {"fit": "short", "n_draws": "200"})
        assert ed.state.study_error == ""
        settings = yaml.safe_load((project / "studies" / "post" / "study.yaml").read_text())
        assert settings["study"] == {"kind": "posterior", "fit": "short", "n_draws": 200}
        ed.new_study()
        ed.save_study_dialog("sim", "simulate", {"streams": ["tank.out"]})
        sim = yaml.safe_load((project / "studies" / "sim" / "study.yaml").read_text())
        assert sim["study"]["flowsheet"] == "../../second.yaml"
    finally:
        ed.worker.stop()


def test_the_csv_style_is_the_projects_and_new_projects_start_with_the_last_chosen(tmp_path):
    """The Studies tab's choice writes the project's aquakin.yaml and becomes the
    default the next project gets with its first study; a project that names
    its style keeps it."""
    first = _study_project(tmp_path / "first")
    second = _study_project(tmp_path / "second")
    third = _study_project(tmp_path / "third")
    (third / "aquakin.yaml").write_text("results: {csv: standard}\n")
    server = get_server(name="aquakin-ui-csv-style-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=first / "flowsheet.yaml")
    try:
        ed.refresh_studies()
        assert ed.state.csv_style == "standard"
        ed.set_csv_style("excel-comma-decimal")
        assert ed.state.csv_style == "excel-comma-decimal"
        assert yaml.safe_load((first / "aquakin.yaml").read_text()) == {
            "results": {"csv": "excel-comma-decimal"}
        }
        assert ed.settings["csv_style"] == "excel-comma-decimal"

        for project, expected in ((second, "excel-comma-decimal"), (third, "standard")):
            ed.open(project / "flowsheet.yaml")
            ed.new_study()
            draft = {**ed.state.study_draft, "streams": ["tank.out"]}
            ed.save_study_dialog("first_study", "simulate", draft)
            assert (project / "studies" / "first_study" / "study.yaml").is_file()
            stored = yaml.safe_load((project / "aquakin.yaml").read_text())
            assert stored == {"results": {"csv": expected}}
            assert ed.state.csv_style == expected  # the list refreshed after the create
    finally:
        ed.worker.stop()


def test_a_csv_style_that_cannot_be_kept_says_why(tmp_path):
    project = _study_project(tmp_path)
    blocked = tmp_path / "blocked"
    blocked.write_text("")  # a file where the preferences folder would be
    worker = _Failing()
    server = get_server(name="aquakin-ui-csv-style-fail-test", client_type="vue3")
    ed = Editor(
        server, worker=worker, path=project / "flowsheet.yaml", settings=Settings(blocked / "ui.json")
    )
    try:
        ed.set_csv_style("excel-comma-decimal")  # the project's file is written all the same
        assert "could not save the preference" in ed.state.message
        assert ed.state.csv_style == "excel-comma-decimal"
        assert "excel-comma-decimal" in (project / "aquakin.yaml").read_text()
        worker.fail = {"set_csv_style"}
        ed.set_csv_style("standard")
        assert "could not set the CSV style: set_csv_style failed" in ed.state.message
        assert ed.state.csv_style == "excel-comma-decimal"  # as the project still has it
        assert "excel-comma-decimal" in (project / "aquakin.yaml").read_text()
    finally:
        ed.worker.stop()
    nofile = Editor(get_server(name="aquakin-ui-csv-nofile", client_type="vue3"), worker=InProcessWorker())
    try:
        nofile.set_csv_style("excel-comma-decimal")
        assert "save the flowsheet first" in nofile.state.message
    finally:
        nofile.worker.stop()


def test_a_run_that_will_write_a_lot_says_so_and_runs_all_the_same(tmp_path, in_process_runs, monkeypatch):
    from aquakin.study import size

    project = _study_project(tmp_path)
    monkeypatch.setattr(size, "WARN_BYTES", 0)  # every estimate is over
    server = get_server(name="aquakin-ui-size-test", client_type="vue3")
    worker = _Failing()
    ed = Editor(
        server,
        worker=worker,
        path=project / "flowsheet.yaml",
        start_run=in_process_runs.start,
    )
    try:
        ed.refresh_studies()
        ed.run_study("short")
        assert "short" in ed._runs  # started, not refused
        assert ed.state.message.startswith("short: this run will write about 0 MB of results")
        assert ed._runs["short"].wait(300)["event"] == "done"
        worker.fail = {"estimate_results"}
        ed.set_ask_replace(False)
        ed.run_study("short")  # the estimate fails: said, and the run goes ahead
        assert "short" in ed._runs
        assert ed.state.message == (
            "short: could not estimate the size of its results: estimate_results failed"
        )
        assert ed._runs["short"].wait(300)["event"] == "done"
    finally:
        ed.stop_runs()
        ed.worker.stop()


def test_one_click_moves_every_unit_on_another_model_to_the_forms(tmp_path):
    """A tank switched to ASM3 offers to bring the influent still on ASM1 along;
    the move is one edit Undo reverses, and it waits for the form's edits."""
    project = _study_project(tmp_path)
    server = get_server(name="aquakin-ui-use-model-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=project / "flowsheet.yaml")
    try:
        ed.on_select({"nodes": ["tank"], "edges": []})
        assert next(r for r in ed.state.sel_rows if r["key"] == "model")["others"] == []
        rows = ed.state.sel_rows
        ed.reshape_form(rows, next(i for i, r in enumerate(rows) if r["key"] == "model"), "asm3")
        model = next(r for r in ed.state.sel_rows if r["key"] == "model")
        assert model["others"] == [{"model": "asm1", "count": 1}]

        ed.use_model("asm1", "asm3", _rows_with(ed, "volume", "lots"))  # not applied
        assert ed.doc.units["feed"].settings["model"] == "asm1"
        ed.use_model("asm1", "asm3", _rows_with(ed, "volume", "1200"))
        assert ed.doc.units["feed"].settings["model"] == "asm3"
        assert ed.doc.units["tank"].settings["volume"] == 1200.0
        assert ed.state.message == "1 unit moved from asm1 to asm3: Undo brings them back"
        assert next(r for r in ed.state.sel_rows if r["key"] == "model")["others"] == []
        ed.use_model("asm2d", "asm3")  # no unit on asm2d: no edit
        ed.undo()
        assert ed.doc.units["feed"].settings["model"] == "asm1"
        assert ed.doc.units["tank"].settings["model"] == "asm3"
    finally:
        ed.worker.stop()


def test_a_clarifier_settles_the_organism_its_new_model_adds(tmp_path):
    """Moved by the form's own model choice, or brought along with the units
    wired to it; either is one edit Undo reverses."""
    units = {
        "tank": {"kind": "cstr", "model": "asm3_2step", "volume": 1000.0,
                 "conditions": {"T": 293.15}},
        "settler": {"kind": "ideal_clarifier", "model": "asm3_2step", "underflow_Q": 100.0,
                    "particulate_species": ["XS", "XH", "XAOB", "XNOB"]},
    }  # fmt: skip
    spec = {"format": 2, "name": "p", "options": {"time_unit": "d"},
            "models": {"asm3_2step": {"source": "shipped"}}, "units": units,
            "connections": ["tank.out -> settler.inlet"]}
    path = tmp_path / "flowsheet.yaml"
    path.write_text(yaml.safe_dump(spec))
    server = get_server(name="aquakin-ui-solids-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=path)
    before, after = ["XS", "XH", "XAOB", "XNOB"], {"XS", "XH", "XAOB", "XNOB", "XAMX"}

    def solids():
        return ed.doc.units["settler"].settings["particulate_species"]

    def choose(unit):
        ed.on_select({"nodes": [unit], "edges": []})
        rows = ed.state.sel_rows
        i = next(i for i, r in enumerate(rows) if r["key"] == "model")
        ed.reshape_form(rows, i, "asm3_2step_anammox")

    try:
        choose("settler")
        assert set(solids()) == after  # XI, XSTO and XSS, not settled before, stay out
        shown = next(r for r in ed.state.sel_rows if r["key"] == "particulate_species")
        assert set(shown["value"]) == after
        ed.undo()
        assert solids() == before and ed.doc.units["settler"].settings["model"] == "asm3_2step"

        choose("tank")
        ed.use_model("asm3_2step", "asm3_2step_anammox")
        assert set(solids()) == after
        ed.undo()
        assert solids() == before
    finally:
        ed.worker.stop()


def test_a_change_of_model_lists_the_names_it_keeps_for_something_else(tmp_path):
    """The feed's SNO is nitrate in ASM1 and nitric oxide in the N2O model, and its
    SALK changes unit in ASM3; a name no moved unit uses is not listed."""
    from aquakin_ui.kept_names import undo_model_change

    units = {
        "feed": {"kind": "influent", "model": "asm1", "Q": 1000.0,
                 "composition": {"SS": 100.0, "SNO": 3.0}},
        "tank": {"kind": "cstr", "model": "asm1", "volume": 500.0, "conditions": {"T": 293.15}},
    }  # fmt: skip
    spec = {"format": 2, "name": "p", "options": {"time_unit": "d"},
            "models": {"asm1": {"source": "shipped"}}, "units": units,
            "connections": ["feed.out -> tank.inlet"]}
    path = tmp_path / "flowsheet.yaml"
    path.write_text(yaml.safe_dump(spec))
    server = get_server(name="aquakin-ui-kept-names-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=path)

    def choose(model):
        ed.on_select({"nodes": ["tank"], "edges": []})
        rows = ed.state.sel_rows
        ed.reshape_form(rows, next(i for i, r in enumerate(rows) if r["key"] == "model"), model)

    try:
        choose("asmn_n2o")
        assert not ed.state.kept_names_open  # the tank itself names none
        ed.use_model("asm1", "asmn_n2o")
        [sno] = ed.state.kept_names
        assert ed.state.kept_names_open and (sno["name"], sno["used"]) == ("SNO", ["feed: composition"])
        assert "Nitric oxide" in sno["new"]["description"]
        assert (ed.state.kept_old, ed.state.kept_new) == ("asm1", "asmn_n2o")

        undo_model_change(ed)
        assert not ed.state.kept_names_open
        assert ed.doc.units["feed"].settings["model"] == "asm1"
        ed.worker.refuse["kept_species"] = "the worker stopped"
        ed.use_model("asm1", "asmn_n2o")
        assert not ed.state.kept_names_open
        assert ed.state.message == (
            "could not compare the species of asm1 and asmn_n2o: the worker stopped")
        del ed.worker.refuse["kept_species"]
        ed.undo()
        choose("asm3")
        ed.use_model("asm1", "asm3")
        assert ed.state.kept_names == []  # asm3 has no SNO, and the feed no SALK
        assert not ed.state.kept_names_open
        ed.undo()
        feed = ed.doc.units["feed"].settings
        ed.doc.apply("feed", {**feed, "composition": {}, "series": "feed.csv"}, None)
        ed.use_model("asm1", "asm3")
        [salk] = ed.state.kept_names
        assert (salk["old"]["unit"], salk["new"]["unit"]) == ("mol/m³", "kmol/m³")
        assert salk["used"][0].startswith("feed: ")  # its table may have the column
    finally:
        ed.worker.stop()


def test_a_change_of_models_undo_takes_back_that_edit_only(tmp_path):
    """The list comes when the worker answers, and the page can be edited until then:
    its button is offered while the change of model is still the last edit, and
    nothing is listed for a change already undone."""
    from aquakin_ui.kept_names import undo_model_change

    units = {
        "feed": {"kind": "influent", "model": "asm1", "Q": 1000.0,
                 "composition": {"SS": 100.0, "SNO": 3.0}},
        "tank": {"kind": "cstr", "model": "asm1", "volume": 500.0, "conditions": {"T": 293.15}},
    }  # fmt: skip
    spec = {"format": 2, "name": "p", "options": {"time_unit": "d"},
            "models": {"asm1": {"source": "shipped"}}, "units": units,
            "connections": ["feed.out -> tank.inlet"]}
    path = tmp_path / "flowsheet.yaml"
    path.write_text(yaml.safe_dump(spec))
    server = get_server(name="aquakin-ui-kept-undo-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=path)
    off_page, held = ed._off_page, []

    def hold(work, done):
        """Keep the comparison's answer until ``answer`` is called."""
        held.append((work, done))

    def change_model():
        ed._off_page = hold
        ed.on_select({"nodes": ["feed"], "edges": []})
        rows = ed.state.sel_rows
        i = next(i for i, r in enumerate(rows) if r["key"] == "model")
        ed.reshape_form(rows, i, "asmn_n2o")
        ed._off_page = off_page

    def answer():
        for work, done in held:
            done(work())
        held.clear()

    def edit_volume(value):
        ed._remember()
        ed.doc.apply("tank", {**ed.doc.units["tank"].settings, "volume": value}, None)

    def now():
        return ed.doc.units["feed"].settings["model"], ed.doc.units["tank"].settings["volume"]

    try:
        change_model()  # answered at once: the button takes it back
        answer()
        assert ed.state.kept_names_open and ed.state.kept_can_undo
        undo_model_change(ed)
        assert now() == ("asm1", 500.0)

        change_model()  # another edit before the answer: listed, without the button
        edit_volume(900.0)
        answer()
        assert ed.state.kept_names_open and not ed.state.kept_can_undo
        ed.state.kept_names_open = False
        ed.undo()
        ed.undo()

        edit_volume(900.0)  # undone before the answer: nothing to list
        change_model()
        ed.undo()
        answer()
        assert not ed.state.kept_names_open and now() == ("asm1", 900.0)

        change_model()  # the feed moved on before the answer: the list is not about it
        ed._remember()
        ed.doc.apply("feed", {**ed.doc.units["feed"].settings, "model": "asm3"}, None)
        answer()
        assert not ed.state.kept_names_open
        ed.undo()
        ed.undo()

        change_model()  # an edit while the list is open (from another window)
        answer()
        edit_volume(700.0)
        undo_model_change(ed)
        assert now() == ("asmn_n2o", 700.0) and not ed.state.kept_names_open
        assert "edited since" in ed.state.message
    finally:
        ed.worker.stop()


def test_a_name_is_found_in_a_setting_as_a_word():
    from aquakin_ui.kept_names import names_in

    assert names_in({"SNO": 3.0}, "SNO") and names_in(["SS", "SNO"], "SNO")
    assert names_in("2*[SNO] + 1", "SNO") and names_in({"law": ["[SNO]"]}, "SNO")
    assert not names_in({"SNO2": 3.0, "a": "xSNO"}, "SNO") and not names_in(3.0, "SNO")


def test_a_clarifier_counts_its_models_solids_once(tmp_path):
    """Placed on ASM2d, or moved there from ASM1, it takes ASM2d's own TSS factors,
    the solids state at 0."""
    spec = {"format": 2, "name": "p", "options": {"time_unit": "d"},
            "models": {"asm2d": {"source": "shipped"}},
            "units": {"tank": {"kind": "cstr", "model": "asm2d", "volume": 1000.0,
                               "conditions": {"T": 293.15}}}}
    path = tmp_path / "flowsheet.yaml"
    path.write_text(yaml.safe_dump(spec))
    server = get_server(name="aquakin-ui-factors-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=path)
    expected = {"XI": 0.75, "XS": 0.75, "XH": 0.9, "XPAO": 0.9, "XPP": 3.23, "XPHA": 0.6,
                "XAUT": 0.9, "XTSS": 0.0, "XMeOH": 1.0, "XMeP": 1.0}  # fmt: skip

    def given(unit):
        settings = ed.doc.units[unit].settings
        return settings.get("tss_factors"), settings.get("tss_factors_per_model_unit")

    try:
        ed.on_dropped({"kind": "clarifier", "position": {"x": 0, "y": 0}})
        placed = ed.state.selected
        assert given(placed) == (expected, True)
        ed.use_model("asm2d", "asm1")
        assert given(placed) == (
            {"XI": 0.75, "XS": 0.75, "XB_H": 0.75, "XB_A": 0.75, "XP": 0.75, "XND": 0.0}, False)
        ed.doc.apply(placed, {"model": "asm1"}, None)  # as placed on ASM1
        ed.use_model("asm1", "asm2d")
        assert given(placed) == (expected, True)
    finally:
        ed.worker.stop()



def test_naming_a_stream_in_the_form_is_an_edit_studies_see(tmp_path):
    """Apply gives the tank's outlet the name, which the spec and the study
    dialog's choices then carry; a name already taken is refused at its field;
    Undo takes the name back."""
    project = _study_project(tmp_path)
    server = get_server(name="aquakin-ui-stream-name-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=project / "flowsheet.yaml")
    try:
        ed.on_select({"nodes": ["tank"], "edges": []})
        assert ed.apply_properties(_rows_with(ed, "stream.out", "effluent"))
        assert ed.doc.to_spec()["streams"] == {"effluent": "tank.out"}
        assert "effluent" in ed._plant_choices()["streams"]
        ed.doc.meta["streams"]["ras"] = "feed.out"
        assert not ed.apply_properties(_rows_with(ed, "stream.out", "ras"))
        assert ed.state.sel_errors == {"stream.out": "ras already names feed.out"}
        del ed.doc.meta["streams"]["ras"]
        ed.undo()
        assert ed.doc.to_spec()["streams"] == {}
    finally:
        ed.worker.stop()


def test_the_plant_settings_apply_as_changed_and_undo(tmp_path):
    project = _study_project(tmp_path)
    server = get_server(name="aquakin-ui-plant-settings-test", client_type="vue3")
    ed = Editor(server, worker=InProcessWorker(), path=project / "flowsheet.yaml")
    try:
        ed.on_select({"nodes": ["tank"], "edges": []})
        ed.on_select({"nodes": [], "edges": []})
        assert ed.state.selected is None and ed.state.focus_help == ""
        before = ed.doc.options
        rows = {r["key"]: r for r in ed.state.plant_rows}
        assert rows["temperature_model"]["value"] == before.get("temperature_model", "")

        ed.set_plant_option("temperature_model", "heat_balance")
        assert ed.doc.options["temperature_model"] == "heat_balance" and ed.state.can_undo
        assert "temperature_model: heat_balance" in yaml.safe_dump(ed.doc.to_spec())
        rows = {r["key"]: r for r in ed.state.plant_rows}
        assert rows["temperature_model"]["value"] == "heat_balance"
        ed.undo()
        assert ed.doc.options == before and not ed.state.can_undo

        # The same value again is no edit.
        ed.set_plant_option("recycle_passes", rows["recycle_passes"]["value"])
        assert not ed.state.can_undo

        # An unreadable field changes nothing, and Save waits until it is corrected.
        ed.set_plant_option("recycle_passes", "lots")
        assert ed.state.plant_errors == {"recycle_passes": ["'lots' is not a whole number"]}
        assert ed.doc.options == before and not ed.state.can_undo
        ed.save_button()
        assert (
            ed.state.message == "The plant setting Recycle passes cannot be read: correct it first"
        )
        ed.set_plant_option("recycle_passes", "4")
        assert ed.state.plant_errors == {} and ed.doc.options["recycle_passes"] == 4
    finally:
        ed.worker.stop()
