"""The Studies tab's refusals, no-ops and run events, driven through an
``Editor`` without a browser."""

import asyncio
import itertools
import threading

import pytest
import yaml
from trame.app import get_server

from aquakin.study import run_study
from aquakin_ui.app import Editor
from tests.conftest import study_project

from .inprocess import InProcessWorker

_names = itertools.count()


@pytest.fixture
def project(tmp_path):
    """The one-tank project, with a second study, ``broken``, whose stream does
    not exist: it builds, and its run fails."""
    project = study_project(tmp_path)
    broken = project / "studies" / "broken"
    broken.mkdir()
    (broken / "study.yaml").write_text(
        "study:\n  kind: simulate\n  time: {t_span: [0, 0.5]}\n  streams: [nope]\n"
    )
    return project


@pytest.fixture
def make_editor(project):
    """``make_editor(**options) -> (editor, worker)``: an editor on ``project``
    with an in-process worker; its runs are stopped and waited for at the end."""
    made = []

    def make(**options):
        server = get_server(name=f"aquakin-ui-runs-{next(_names)}", client_type="vue3")
        worker = InProcessWorker()
        made.append(Editor(server, worker=worker, path=project / "flowsheet.yaml", **options))
        return made[-1], worker

    yield make
    for ed in made:
        ed.stop_runs()
        for run in list(ed._runs.values()):
            run.wait(60)


@pytest.fixture
def editor(make_editor):
    return make_editor()


def test_actions_on_a_study_that_is_not_listed_send_nothing(editor):
    ed, worker = editor
    sent = len(worker.sent)
    ed.run_study("nope")
    ed.freeze_study("nope")
    ed.unfreeze_study("nope")
    ed.copy_study("nope")
    ed.rename_study("nope")
    ed.delete_study("nope")
    ed.cancel_run("nope")
    assert worker.sent[sent:] == [] and ed._runs == {}
    assert not ed.state.study_confirm_open


def test_a_copy_takes_the_first_free_name(editor):
    ed, worker = editor
    ed.copy_study("short")
    ed.copy_study("short")
    names = [st["name"] for st in ed.state.studies]
    assert names == ["broken", "short", "short_copy", "short_copy2"]
    assert [f["name"] for c, f in worker.sent if c == "copy_study"] == ["short_copy", "short_copy2"]


def test_a_refused_study_command_is_reported_by_name(editor):
    ed, worker = editor
    worker.refuse["freeze_study"] = "the folder is read-only"
    ed.freeze_study("short")
    assert ed.state.message == "freeze study failed: the folder is read-only"
    assert not ed._study("short")["frozen"]


def test_a_study_list_the_worker_refuses_keeps_the_last_one(editor):
    ed, worker = editor
    listed = list(ed.state.studies)
    worker.refuse["list_studies"] = "permission denied"
    ed.refresh_studies()
    assert ed.state.message == "could not list the studies: permission denied"
    assert ed.state.studies == listed


def test_an_unreadable_form_edit_holds_a_run_back(editor):
    """Run carries the form's unapplied edits; when they cannot be read the run
    waits (and the field is named) rather than running the old settings."""
    ed, _ = editor
    ed.on_select({"nodes": ["tank"], "edges": []})
    rows = [{**r, "value": "big"} if r["key"] == "volume" else r for r in ed.state.sel_rows]
    ed.run_study("short", pending=rows)
    assert ed._runs == {} and set(ed.state.sel_errors) == {"volume"}


def test_a_question_answered_after_its_study_went_does_nothing(editor):
    """The study is listed with results, so Run asks; the list is refreshed
    without it (its folder deleted meanwhile) before the answer comes."""
    ed, worker = editor
    ed.state.studies = [
        {**st, "has_results": True} if st["name"] == "short" else st for st in ed.state.studies
    ]
    ed.run_study("short")
    assert ed.state.study_confirm_open
    ed.state.studies = [st for st in ed.state.studies if st["name"] != "short"]
    sent = len(worker.sent)
    ed.answer_study("go")
    assert ed._runs == {} and worker.sent[sent:] == []


def test_a_failed_run_is_reported_and_its_events_applied_on_the_pages_loop(editor):
    """A run's events arrive on its reader thread; with a page served they are
    applied on the page's loop. A run that fails reports aquakin's message.
    A real run process, so its ``error`` event is the one the process writes."""
    ed, _ = editor
    applied = []
    original = ed._apply_run_event
    ed._apply_run_event = lambda name, event: (
        applied.append((event["event"], threading.current_thread())),
        original(name, event),
    )

    async def go():
        ed.run_study("broken")
        assert ed._study("broken")["running"]
        loop = asyncio.get_running_loop()
        end = loop.time() + 300
        while "broken" in ed._runs and loop.time() < end:
            await asyncio.sleep(0.05)

    asyncio.run(go())
    assert applied and applied[-1][0] == "error"
    assert {t for _, t in applied} == {threading.main_thread()}
    assert ed.state.message.startswith("broken failed: Unknown stream 'nope'")
    assert "KeyError" not in ed.state.message
    assert "broken" not in ed.state.study_progress


def test_closing_the_editor_cancels_every_run(make_editor, in_process_runs):
    ed, _ = make_editor(start_run=in_process_runs.start)
    in_process_runs.hold()  # still running when the editor closes
    ed.run_study("short")
    run = ed._runs["short"]
    ed.stop_runs()
    assert run.cancelled
    in_process_runs.release()
    assert run.wait(300)["event"] == "cancelled"
    assert ed.state.message == "short: cancelled"


def test_a_study_is_renamed_with_the_name_typed_in_the_question(editor, project):
    ed, worker = editor
    ed.rename_study("short")
    assert ed.state.study_confirm_open and ed.state.study_confirm_kind == "rename"
    assert ed.state.study_rename_to == "short" and not ed.state.study_confirm_copy
    ed.state.study_rename_to = "base "  # what is typed, trailing space and all
    ed.answer_study("go")
    assert [st["name"] for st in ed.state.studies] == ["base", "broken"]
    assert (project / "studies" / "base" / "study.yaml").is_file()

    # aquakin's refusal is shown as it stands, and nothing moves.
    ed.rename_study("base")
    ed.state.study_rename_to = "broken"
    ed.answer_study("go")
    assert ed.state.message == f"rename study failed: {project / 'studies' / 'broken'} already exists"
    ed.rename_study("base")
    ed.answer_study("cancel")
    assert [st["name"] for st in ed.state.studies] == ["base", "broken"]
    assert worker.count("rename_study") == 2


def test_deleting_asks_first_and_moves_the_study_to_the_trash(make_editor, project, in_process_runs):
    """A study without results is asked about without "Copy first"; one with
    results offers it, and the copy keeps them in the project."""
    ed, worker = make_editor(start_run=in_process_runs.start)
    ed.delete_study("broken")
    assert ed.state.study_confirm_kind == "delete" and not ed.state.study_confirm_copy
    assert "Its results" not in ed.state.study_confirm_text
    ed.answer_study("cancel")
    assert worker.count("delete_study") == 0
    ed.delete_study("broken")
    ed.answer_study("go")
    assert [st["name"] for st in ed.state.studies] == ["short"]
    [trashed] = (project / "trash").iterdir()
    assert trashed.name.startswith("broken-") and (trashed / "study.yaml").is_file()

    ed.run_study("short")
    assert ed._runs["short"].wait(300)["event"] == "done"
    ed.delete_study("short")
    assert ed.state.study_confirm_copy and "Its results go with it" in ed.state.study_confirm_text
    ed.answer_study("copy")
    assert [(st["name"], st["has_results"]) for st in ed.state.studies] == [("short_copy", True)]
    assert len(list((project / "trash").iterdir())) == 2


def test_a_studys_warnings_show_on_its_card_and_with_its_results(editor, project):
    """After the run, and in a run record from before warnings were kept."""
    ed, worker = editor
    folder = project / "studies" / "short"
    run_study(folder)

    def show(kept):
        record = yaml.safe_load((folder / "run.yaml").read_text())
        record.pop("warnings")
        if kept is not None:
            record["warnings"] = kept
        (folder / "run.yaml").write_text(yaml.safe_dump(record))
        ed.refresh_studies()
        ed.show_results("short")
        card, s = ed._study("short"), ed.state
        assert (card["warned"], card["warned_heading"]) == (
            s.results_warnings, s.results_warned_heading
        )  # fmt: skip
        return s.results_warned_heading, s.results_warnings, s.results_unrecorded

    assert show([{"class": "A", "message": "the feed ends"}]) == ("1 warning", ["the feed ends"], "")
    assert show([]) == ("", [], "")
    heading, lines, unrecorded = show(None)
    assert (heading, lines) == ("", []) and "not recorded" in unrecorded
