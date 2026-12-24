"""Labels applied together leave no failed ``fast gate``, and no cancelled run passes it.

GitHub reads a required check from a commit's newest check suite, and a job
skipped by its ``if:`` satisfies one. So no run a label starts may be cancelled by
another (its failed gate could be the newest), and a gate whose run is cancelled
must fail rather than skip. The workflow's expressions are evaluated per event.
"""

import re

import pytest
import yaml

from tests.github_expressions import WORKFLOW, evaluate, run_step

CI = yaml.safe_load(WORKFLOW.read_text())
GATE = CI["jobs"]["fast-gate"]
#: The jobs that start the suites ``full-ci`` asks for (``heavy`` follows ``heavy-gate``).
FULL_CI_JOBS = ("slow", "docs-examples-slow", "heavy-gate", "validation")


def _event(name, action="", label=None, labels=(), run_id="1", ref="refs/pull/7/merge", sha="c0"):
    return {
        "github.workflow": "CI",
        "github.event_name": name,
        "github.event.action": action,
        "github.event.label.name": label,
        "github.event.pull_request.labels.*.name": list(labels),
        "github.run_id": run_id,
        "github.ref": ref,
        "github.sha": sha,
    }


def _group(event):
    group = CI["concurrency"]["group"]
    return re.sub(r"\$\{\{(.*?)\}\}", lambda m: str(evaluate(m.group(1), event)), group, flags=re.S)


def test_two_labels_applied_at_once_do_not_cancel_each_other_or_the_push_run():
    first = _event("pull_request", "labeled", "test-weakening-approved", run_id="101")
    second = _event("pull_request", "labeled", "numbers-changed-approved", run_id="102")
    push = _event("pull_request", "synchronize", run_id="103")
    assert len({_group(first), _group(second), _group(push)}) == 3


def test_a_new_push_to_a_pull_request_supersedes_its_last_run_and_a_merge_supersedes_none():
    pushes = [_event("pull_request", "synchronize", run_id=run) for run in ("101", "102")]
    assert _group(pushes[0]) == _group(pushes[1])
    assert evaluate(CI["concurrency"]["cancel-in-progress"], pushes[1]) is True
    merges = [_event("push", run_id=sha, ref="refs/heads/main", sha=sha) for sha in ("c1", "c2")]
    assert _group(merges[0]) != _group(merges[1])
    assert evaluate(CI["concurrency"]["cancel-in-progress"], merges[1]) is False


@pytest.mark.parametrize("job", FULL_CI_JOBS)
def test_the_slow_suites_start_for_the_full_ci_label_and_not_again_for_each_other_label(job):
    condition = CI["jobs"][job]["if"]
    both = ("full-ci", "numbers-changed-approved")
    assert evaluate(condition, _event("pull_request", "labeled", "full-ci", both))
    assert not evaluate(condition, _event("pull_request", "labeled", "numbers-changed-approved", both))
    assert evaluate(condition, _event("pull_request", "synchronize", labels=both))
    assert not evaluate(condition, _event("pull_request", "synchronize"))
    assert evaluate(condition, _event("push"))


@pytest.mark.parametrize("job", FULL_CI_JOBS)
def test_a_pull_request_opened_and_labelled_at_once_starts_the_slow_suites_once(job):
    """``opened`` can already list a label added a second later (#1827), and the
    label's own event follows it. A later push or a reopening has no such event."""
    condition = CI["jobs"][job]["if"]
    starts = {
        action: bool(evaluate(condition, _event("pull_request", action, label, ["full-ci"])))
        for action, label in (("opened", None), ("labeled", "full-ci"), ("synchronize", None), ("reopened", None))
    }
    assert starts == {"opened": False, "labeled": True, "synchronize": True, "reopened": True}


def test_the_slow_suites_are_not_behind_the_gate():
    """The gate accepts a skipped job, so one it needs could not be left out of ``opened``."""
    follow = {name for name, job in CI["jobs"].items() if job.get("needs") in FULL_CI_JOBS}
    assert follow  # the job heavy-gate starts
    assert not {*FULL_CI_JOBS, *follow} & set(GATE["needs"])


def _gate(**results):
    context = {f"needs.{job}.result": "success" for job in GATE["needs"]}
    context |= {f"needs.{job}.result": result for job, result in results.items()}
    return run_step(GATE["steps"][0], context, "").returncode


@pytest.mark.parametrize("job", GATE["needs"])
def test_the_gate_fails_on_a_cancelled_or_failed_job(job):
    assert _gate() == 0
    assert _gate(**{job: "skipped"}) == 0
    assert _gate(**{job: "cancelled"}) != 0
    assert _gate(**{job: "failure"}) != 0


@pytest.mark.parametrize("action", ["opened", "synchronize", "reopened", "labeled"])
def test_the_gate_runs_even_in_a_cancelled_run(action):
    """``always()`` alone runs a job of a cancelled run; ``!cancelled()`` or no
    status function would skip it, and a skipped required check passes."""
    assert evaluate(GATE["if"], _event("pull_request", action))
    assert "always()" in GATE["if"]
    assert "cancelled()" not in GATE["if"]
