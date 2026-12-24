"""A label run's ``fast gate`` takes the result of the commit's push run.

The label run skips the lint, type and test jobs and is the newest, so its gate
is the one GitHub reads (#1792). ``scripts/check_push_run.py`` is run here
against a fake GitHub whose runs change each time the script sleeps, and
``ci.yml`` is checked for the jobs it must name.
"""

import pytest
import yaml

from tests.github_expressions import WORKFLOW, evaluate, run_step, workflow_step
from tests.script_repo import load_script

check = load_script("check_push_run")
GATE = yaml.safe_load(WORKFLOW.read_text())["jobs"]["fast-gate"]

NAMES = (
    "lint (ruff)", "typecheck (pyright)", "unit tests (py3.12)", "unit tests (py3.15)",
    "integration tests (py3.14 shard 1/6)", "ui tests (py3.12)", "docs examples",
)  # fmt: skip


def _run(number, status="completed", conclusion="success", *, default="success", **jobs):
    """A run whose jobs all concluded ``default``, except those ``jobs`` names by first word."""
    listed = [{"name": n, "conclusion": jobs.get(n.split()[0], default)} for n in NAMES]
    listed += [{"name": "docs examples (slow pages)", "conclusion": "failure"}, {"name": "fast gate", "conclusion": None}]
    return {"id": number, "status": status, "conclusion": conclusion, "jobs": listed}


def _label_run(number):
    return _run(number, default="skipped")


OWN = _label_run(50)


class FakeGitHub:
    """The runs of a commit at each look; the last stays."""

    def __init__(self, *looks):
        self.looks = list(looks)
        self.asked = []

    def workflow_runs(self, workflow, sha, event):
        assert (workflow, sha, event) == ("ci.yml", "c0", "pull_request")
        if isinstance(self.looks[0], Exception):
            raise self.looks[0]
        return self.looks[0]

    def run_jobs(self, run_id):
        self.asked.append(run_id)
        return next(r["jobs"] for r in self.looks[0] if r["id"] == run_id)

    def sleep(self, seconds):
        assert seconds == check.INTERVAL
        if len(self.looks) > 1:
            self.looks.pop(0)


def _main(github, minutes=10):
    args = ["--repo", "o/r", "--sha", "c0", "--run-id", "50", "--minutes", str(minutes)]
    return check.main(args, github, github.sleep)


def test_a_label_on_a_commit_whose_tests_failed_leaves_the_gate_red(capsys):
    """As on f572d9b2, whose label run was green over two failed unit jobs."""
    assert _main(FakeGitHub([OWN, _run(40, conclusion="failure", unit="failure")])) == 1
    out = capsys.readouterr().out
    assert "- unit tests (py3.12): failure\n- unit tests (py3.15): failure" in out


def test_a_label_on_a_tested_commit_passes_whatever_else_failed():
    """The failed slow page is another job, and the push run's own gate may be red
    for want of the label just added."""
    assert _main(FakeGitHub([OWN, _run(40, conclusion="failure")])) == 0


def test_the_gate_waits_for_a_running_push_run_and_then_takes_its_result(capsys):
    running = _run(40, "in_progress", None, unit=None)
    assert _main(FakeGitHub([OWN, running], [OWN, running], [OWN, _run(40)])) == 0
    assert capsys.readouterr().out.count("Waiting for unit tests (py3.12), unit tests (py3.15).") == 2
    assert _main(FakeGitHub([OWN, running], [OWN, _run(40, unit="cancelled")])) == 1


def test_the_gate_waits_for_a_push_run_that_has_not_listed_its_jobs():
    unlisted = {"id": 40, "status": "queued", "conclusion": None, "jobs": []}
    partly = {**_run(40, "in_progress", None), "jobs": _run(40)["jobs"][:2]}
    approval = {**unlisted, "status": "completed", "conclusion": "action_required"}
    for first in ([OWN], [OWN, unlisted], [OWN, partly], [OWN, approval]):
        assert _main(FakeGitHub(first, [OWN, _run(40)])) == 0
        assert _main(FakeGitHub(first, [OWN, _run(40, ui="failure")])) == 1


def test_the_newest_push_run_counts_and_label_runs_are_asked_once():
    """A reopened pull request has two push runs; one cancelled before any job
    started says nothing."""
    empty = {"id": 45, "status": "completed", "conclusion": "cancelled", "jobs": []}
    waiting = [_label_run(60), OWN, _run(42, "in_progress", None, ui=None), _run(40, unit="failure")]
    github = FakeGitHub(waiting, [_label_run(60), OWN, empty, _run(42), _run(40, unit="failure")])
    assert _main(github) == 0
    assert github.asked == [60, 42, 45, 42]


def test_a_push_run_that_never_answers_fails_the_gate_and_says_what_to_do(capsys):
    assert _main(FakeGitHub([OWN]), minutes=3) == 1
    out = capsys.readouterr().out
    assert out.count("Waiting for the push run.") == 3
    assert "No result from the push run of c0 after 3 minutes" in out


def test_a_lost_request_is_repeated_but_not_forever():
    lost = RuntimeError("HTTP 502")
    assert _main(FakeGitHub(lost, lost, [OWN, _run(40)])) == 0
    with pytest.raises(RuntimeError, match="HTTP 502"):
        _main(FakeGitHub(lost))


# --- the workflow ------------------------------------------------------------------


def test_the_script_waits_for_exactly_the_jobs_a_label_run_skips():
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    event = {"github.event_name": "pull_request", "github.event.action": "labeled"}
    skipped = [jobs[j]["name"] for j in GATE["needs"] if not evaluate(jobs[j].get("if", "always()"), event)]
    assert sorted(name.split(" (py${{")[0] for name in skipped) == sorted(check.JOBS)


@pytest.mark.parametrize(
    ("event", "action", "runs"),
    [
        ("pull_request", "labeled", True),
        ("pull_request", "synchronize", False),
        ("push", "", False),
        ("merge_group", "checks_requested", False),
    ],
)
def test_only_a_label_runs_gate_waits_and_it_asks_about_its_own_commit(event, action, runs):
    step = workflow_step("fast-gate", "Require the push run's checks on a label run")
    context = {
        "github.event_name": event,
        "github.event.action": action,
        "github.event.pull_request.head.sha": "c0",
        "github.repository": "o/r",
        "github.run_id": "50",
        "github.token": "token",
    }
    assert evaluate(step["if"], context) is runs
    if runs:
        out = run_step(step, context, 'python() { printf "%s " "$GH_TOKEN" "$@"; }').stdout
        assert out == "token scripts/check_push_run.py --repo o/r --sha c0 --run-id 50 "


def test_the_gate_can_read_the_runs_and_outlasts_the_wait():
    assert GATE["permissions"]["actions"] == "read"
    assert GATE["timeout-minutes"] > check.MINUTES
