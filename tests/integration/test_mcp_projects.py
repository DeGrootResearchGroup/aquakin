"""``aquakin mcp``'s tools that change a project, through a real MCP client:
writing a flowsheet, and creating, editing, running and reading studies. Each
answer is compared with the aquakin function the editor's worker calls."""

from __future__ import annotations

import sys
import time

import pytest

pytest.importorskip("mcp", reason="the mcp extra is not installed")

import aquakin.study as st
from aquakin.mcp import runs
from aquakin.plant.spec import load_spec_file, write_spec
from tests.conftest import study_project
from tests.integration.mcp_client import error, value

#: Seconds a real half-day run of the one-tank plant may take (it compiles).
RUN_TIMEOUT = 300


@pytest.fixture
def project(tmp_path):
    return study_project(tmp_path)


def _finished(path) -> dict:
    """Wait for the run this process started last to end; the study's status after."""
    proc, _ = runs._STARTED[-1]
    assert proc.wait(RUN_TIMEOUT) is not None
    return value("study_status", path=str(path))


def test_write_flowsheet_writes_what_the_editor_writes_and_refuses_to_overwrite(project):
    spec = load_spec_file(project / "flowsheet.yaml")
    target = project / "second.yaml"
    written = value("write_flowsheet", path=str(target), spec=spec)
    assert written == load_spec_file(target)
    assert written == write_spec(spec, project / "third.yaml")
    message = error("write_flowsheet", path=str(target), spec=spec)
    assert message.endswith(
        f"FileExistsError: {target} already exists; read it with read_flowsheet, then "
        f"write it again with replace=true to overwrite it"
    )
    # Following the advice: read it, write it again with replace.
    spec["units"]["tank"]["volume"] = 1500.0
    value("write_flowsheet", path=str(target), spec=spec, replace=True)
    assert load_spec_file(target)["units"]["tank"]["volume"] == 1500.0


def test_a_flowsheet_that_does_not_check_out_writes_nothing(project):
    spec = load_spec_file(project / "flowsheet.yaml")
    spec["units"]["tank"]["volume"] = "lots"
    target = project / "broken.yaml"
    assert error("write_flowsheet", path=str(target), spec=spec).endswith(
        "SpecError: units.tank: 'volume' must be a real number, got 'lots'"
    )
    assert not target.exists()


def test_reading_tools_answer_as_aquakin_study_does(project):
    assert value("list_studies", project=str(project)) == st.list_studies(project)
    assert value("study_settings") == {**st.study_form(), "templates": st.project_templates()}
    flowsheet = project / "flowsheet.yaml"
    assert value("study_choices", flowsheet=str(flowsheet)) == st.plant_choices(flowsheet)
    short = project / "studies" / "short"
    assert value("read_study", path=str(short)) == st.read_study(short)


def test_new_project_copies_a_template_and_refuses_to_write_over_it(tmp_path):
    made = value("new_project", folder=str(tmp_path / "plant"), template="bsm1")
    assert made == st.new_project(tmp_path / "twin", "bsm1") | {
        "project": str(tmp_path / "plant"),
        "flowsheet": str(tmp_path / "plant" / "flowsheet.yaml"),
        "studies": [str(tmp_path / "plant" / "studies" / s) for s in ("dry_weather", "steady")],
    }
    assert [s["name"] for s in value("list_studies", project=made["project"])] == [
        "dry_weather",
        "steady",
    ]
    message = error("new_project", folder=made["project"], template="bsm1")
    assert message.endswith(
        f"StudyError: {made['project']} already holds studies/dry_weather, studies/steady, "
        "flowsheet.yaml: start "
        "the bsm1 project in an empty folder, or one without these"
    )


def test_a_study_is_created_updated_run_and_read(project):
    study = {"kind": "simulate", "streams": ["tank"], "description": "a new one"}
    path = value("create_study", project=str(project), name="new", study=study)
    assert path == str(project / "studies" / "new")
    assert value("read_study", path=path)["description"] == "a new one"

    updated = st.read_study(path) | {"description": "edited"}
    assert value("update_study", path=path, study=updated) == path
    assert st.read_study(path)["description"] == "edited"

    started = value("run_study", path=path)
    assert started["running"] is not None or started["state"] == "fresh"  # under way, or done
    status = _finished(path)
    assert status["state"] == "fresh" and status["has_results"] and status["running"] is None
    assert value("study_results", path=path) == st.study_results(path)

    # Results are not replaced unless asked; following the advice replaces them.
    assert error("run_study", path=path).endswith(
        "study new already has results; run it with replace=True to replace them, "
        "or --replace on the command line (copy the study first to keep them)"
    )
    value("run_study", path=path, replace=True)
    assert _finished(path)["state"] == "fresh"


def test_a_study_not_running_has_no_run(project):
    status = value("study_status", path=str(project / "studies" / "short"))
    assert status == {
        "state": "not run",
        "has_results": False,
        "reasons": [],
        "notes": [],
        "warnings": None,
        "running": None,
    }


def test_a_run_started_elsewhere_is_followed_and_cancelled(project, hold_run):
    path = project / "studies" / "short"
    held = hold_run(path)
    status = value("study_status", path=str(path))
    assert status["running"]["progress"]["message"] == "step 3"
    assert error("run_study", path=str(path)).endswith(
        "study short is running; run it once the run has ended, or cancel the run first"
    )
    assert value("cancel_study", path=str(path))["running"] is not None  # stops at its next report
    held.stdin.write("next\n")
    held.stdin.flush()
    assert held.stdout.readline() == "cancelled\n"
    assert held.wait(60) == 0
    assert error("cancel_study", path=str(path)).endswith("study short is not running")


def test_a_run_that_fails_is_recorded_with_aquakins_message(project):
    path = project / "studies" / "short"
    (path / "study.yaml").write_text("study:\n  kind: simulate\n  streams: [nowhere]\n")
    value("run_study", path=str(path))
    status = _finished(path)
    assert status["state"] == "failed"
    assert status["reasons"] == [
        "UnknownUnitError: \"Unknown unit 'nowhere' in endpoint 'nowhere'.\""
    ]


def test_a_run_refused_as_it_starts_says_why(project, hold_run, monkeypatch):
    """Another program may take the study between the server's look and the
    run's start: the run then refuses, and the assistant is told why."""
    import aquakin.study.running as running

    path = project / "studies" / "short"
    hold_run(path)
    monkeypatch.setattr(running, "refuse_while_running", lambda folder, action: None)
    message = error("run_study", path=str(path))
    assert message.endswith(
        "the run of study short did not start: error: study short is already running"
        f" (since {st.check_study(path).running['started']}); wait for it to end, or "
        "cancel it"
    )


def test_a_run_that_fails_after_it_began_is_not_reported_as_refused(project, monkeypatch):
    """A run that held its study and then failed with a StudyError also exits
    with 2; seen only after it ended, it is the recorded failure, not a refusal.
    Its error log, which only a refusal needs, is gone once the call returns."""
    import aquakin.study.running as running
    from aquakin.mcp import runs

    path = project / "studies" / "short"
    (path / "study.yaml").write_text(
        "study:\n  kind: simulate\n  streams: [tank]\n  initial_state: missing.yaml\n"
    )
    monkeypatch.setattr(running, "run_state", lambda folder: None)  # never seen holding it
    proc = runs.start_run(path)
    assert proc.returncode == 2
    status = st.check_study(path)
    assert status.state == "failed" and "missing.yaml" in status.reasons[0]
    assert not runs._STARTED[-1][1].exists()


def test_a_run_goes_on_after_the_server_exits(project):
    """The assistant's app closes the ``aquakin mcp`` process; the run it
    started finishes and records its results."""
    import asyncio

    from mcp import Client, StdioServerParameters

    path = project / "studies" / "short"
    server = StdioServerParameters(command=sys.executable, args=["-m", "aquakin", "mcp"])

    async def start():
        async with Client(server) as client:
            result = await client.call_tool("run_study", {"path": str(path)})
            assert not result.is_error, result.content[0].text

    asyncio.run(start())  # the server has exited when this returns
    end = time.monotonic() + RUN_TIMEOUT
    while st.check_study(path).state != "fresh":
        assert time.monotonic() < end, "the run did not finish after its server exited"
        time.sleep(0.1)
    assert st.check_study(path).running is None


def test_copy_freeze_and_unfreeze(project):
    short = project / "studies" / "short"
    copy = value("copy_study", path=str(short), name="kept")
    assert copy == str(project / "studies" / "kept")
    assert value("freeze_study", path=copy)["state"] == "not run"
    assert st.check_study(copy).frozen
    assert not value("unfreeze_study", path=copy)["running"]
    assert not st.check_study(copy).frozen
    names = [s["name"] for s in value("list_studies", project=str(project))]
    assert names == ["kept", "short"]


def test_unfreezing_a_study_with_results_needs_discard_results(project):
    short = project / "studies" / "short"
    st.run_study(short)
    st.freeze_study(short)
    assert "discard_results=True" in error("unfreeze_study", path=str(short))
    assert st.check_study(short).frozen
    status = value("unfreeze_study", path=str(short), discard_results=True)
    assert not status["has_results"] and not st.check_study(short).frozen


def test_rename_and_delete_a_study_as_the_editor_does(project):
    """The tools answer the folders ``rename_study`` / ``delete_study`` give, and
    keep their refusal of a study with results."""
    short = project / "studies" / "short"
    renamed = value("rename_study", path=str(short), name="base")
    assert renamed == str(project / "studies" / "base") and not short.exists()
    st.run_study(renamed)
    assert "discard_results=True" in error("delete_study", path=renamed)
    trashed = value("delete_study", path=renamed, discard_results=True)
    assert trashed.startswith(str(project / "trash" / "base-"))
    assert st.check_study(trashed).has_results  # the results moved with it
    assert value("list_studies", project=str(project)) == []


def test_two_studies_run_at_once_and_each_finishes(project):
    """A run is a study's own: another study runs beside it, and ending runs
    are forgotten (their logs removed) only once they have ended."""
    short = project / "studies" / "short"
    other = st.copy_study(short, "other")
    value("run_study", path=str(short))
    first, first_log = runs._STARTED[-1]
    value("run_study", path=str(other))
    for proc, _ in list(runs._STARTED):
        assert proc.wait(RUN_TIMEOUT) is not None
    assert st.check_study(short).state == "fresh" and st.check_study(other).state == "fresh"
    value("run_study", path=str(short), replace=True)  # starting a run forgets ended ones
    assert first not in [proc for proc, _ in runs._STARTED] and not first_log.exists()
    _finished(short)


def test_query_results_reads_a_slice_and_refuses_a_whole_long_run(project):
    """The tool answers as ``read_results`` does; a table read whole past the
    default limit is refused, and the narrower request it suggests is answered."""
    import numpy as np

    path = project / "studies" / "short"
    t = np.arange(3000) / 1000
    st.write_trajectory(path / "results" / "streams.csv", t, {"tank.SNH": 30 - t, "tank.Q": 0 * t + 2000})
    index = value("study_results", path=str(path))["index"]
    assert index["tables"]["streams"]["rows"] == 3000
    window = value("query_results", path=str(path), table="streams", columns=["*.SNH"], t=[1, 1.002])
    assert window == st.read_results(path, "streams", columns=["*.SNH"], t=(1, 1.002))
    assert window["t"] == [1.0, 1.001, 1.002]
    stats = value("query_results", path=str(path), table="streams", stats=True)
    assert stats["stats"]["tank.Q"]["mean"] == 2000.0
    message = error("query_results", path=str(path), table="streams")
    assert message.endswith(
        "StudyError: streams: 3000 rows of 2 columns is 9000 values, more than 2000; ask for "
        "fewer columns, a t window, every=5, or stats"
    )
    thinned = value("query_results", path=str(path), table="streams", every=5)
    assert len(thinned["t"]) == 600 and thinned["columns"]["tank.Q"][0] == 2000.0


def test_replies_from_results_that_are_out_of_date_say_so(project):
    """A query, a chart and a comparison of a study whose flowsheet changed, or
    whose results were edited, say so; of a fresh one they say nothing."""
    pytest.importorskip("matplotlib", reason="the chart's PNG needs matplotlib")
    from aquakin.mcp import charts

    path = project / "studies" / "short"
    st.run_study(path)
    ask = {"path": str(path), "table": "streams", "columns": ["tank.SNH"]}

    def replies():
        return (
            value("query_results", **ask),
            charts.chart(str(path), ["tank"], ["SNH"]).summary,
            charts.compare([str(path)], "tank", "SNH").summary,
        )

    query, chart, compared = replies()
    assert "out_of_date" not in query and "results of study" not in chart + compared
    fresh = query["columns"]

    spec = load_spec_file(project / "flowsheet.yaml")
    spec["units"]["tank"]["volume"] = 1500.0
    write_spec(spec, project / "flowsheet.yaml")
    said = "The results of study short are stale: the flowsheet has changed."
    query, chart, compared = replies()
    assert query["out_of_date"] == said and query["columns"] == fresh
    assert chart.endswith(f"\n\n{said}") and compared.endswith(f"\n\n{said}")

    with open(path / "results" / "streams.csv", "a") as handle:
        handle.write("\n")
    assert replies()[0]["out_of_date"] == (
        "The results of study short are damaged: results/streams.csv has been edited."
    )


def test_a_projects_csv_style_is_read_and_set_as_aquakin_study_does(project):
    assert value("project_settings", project=str(project)) == st.project_settings(project)
    assert value("project_settings", project=str(project))["csv"] == "standard"
    changed = value("set_csv_style", project=str(project), style="excel-comma-decimal")
    assert changed["csv"] == "excel-comma-decimal" and changed["set"]
    assert st.project_settings(project) == changed
    assert error("set_csv_style", project=str(project), style="tab").endswith(
        "StudyError: 'tab' is not a CSV style; the styles are ['standard', 'excel-comma-decimal']"
    )


def test_preview_table_answers_as_aquakin_study_does(project):
    table = project / "storm.csv"
    table.write_text("t,Q,SNH,tank.out.TN\n0,2000,20,1\n1,4000,30,2\n")
    flowsheet = project / "flowsheet.yaml"
    got = value("preview_table", path=str(table), flowsheet=str(flowsheet))
    assert got == st.preview_table(table, flowsheet)
    assert got["table"]["rows"] == 2
    assert value("preview_table", path=str(table)) == st.preview_table(table)
    assert error("preview_table", path=str(project / "nope.csv")).endswith(
        f"StudyError: {project / 'nope.csv'} does not exist"
    )


def test_estimate_results_answers_as_aquakin_study_does(project):
    path = project / "studies" / "short"
    estimate = value("estimate_results", path=str(path))
    assert estimate == st.estimate_results(path)
    assert estimate["rows"] == 3 and estimate["warning"] is None


def test_mass_balance_answers_as_aquakin_study_does(project):
    """The tool gives ``study_mass_balance``'s reply for a run (run in this
    process: the tool reads only the saved results), the components asked
    for, and aquakin's message for a study with none."""
    path = project / "studies" / "short"
    assert error("mass_balance", path=str(path)).endswith(
        "StudyError: study short has no results; run it first"
    )
    st.run_study(path)
    assert value("mass_balance", path=str(path)) == st.study_mass_balance(path)
    only_n = value("mass_balance", path=str(path), components=["N"])
    assert list(only_n["components"]) == ["N"]
    assert only_n["components"]["N"] == st.study_mass_balance(path)["components"]["N"]


def test_run_study_refuses_results_with_the_run_s_own_check(project):
    """The tool refuses a study with results by the check ``run_study`` makes
    (``refuse_replacing_results``), so the two give one message, and starts no run."""
    from aquakin.study.common import RUN_FILE, StudyError

    path = project / "studies" / "short"
    (path / RUN_FILE).write_text("outcome: finished\n", encoding="utf-8")
    with pytest.raises(StudyError) as raised:
        st.run_study(path)
    started = len(runs._STARTED)
    assert error("run_study", path=str(path)).endswith(f"StudyError: {raised.value}")
    assert len(runs._STARTED) == started
