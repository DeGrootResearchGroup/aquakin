"""The CI workflow under the merge queue (``merge_group``).

The queue merges a PR only once the required checks pass on the combination of
``main``, the PRs ahead of it and the PR itself. A required check that skips on
``merge_group`` reports nothing, so the queue waits forever. A check that runs
there but needs a pull request (its base ref, its diff) fails every queued PR.
So which jobs run on a queue event is pinned here, by evaluating each job's
``if:`` as GitHub would for a ``merge_group`` event.

The evaluator (``tests/github_expressions.py``) reads an event property the
queue event does not carry (a PR's labels, a label name) as null, as GitHub
does, and a skipped job's ``needs.<job>.outputs`` as empty.
"""

from pathlib import Path

import pytest
import yaml

from tests.github_expressions import evaluate

ROOT = Path(__file__).resolve().parents[2]

#: Jobs that must run on a queue event: the required checks, every job
#: ``fast gate`` needs that is not about the PR's own diff, and the strict docs
#: build (cheap, and two PRs can break it together).
RUN_IN_QUEUE = {
    "lint", "typecheck", "fast-gate", "unit", "integration", "ui", "docs-examples", "docs",
}  # fmt: skip

CONTEXT = {
    "github.event_name": "merge_group",
    "github.event.action": "",
    "github.ref": "refs/heads/gh-readonly-queue/main/pr-1-abc",
}


def _workflow():
    return yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())


def runs_in_queue(job):
    return bool(evaluate(str(job.get("if", "true")), CONTEXT)) if "if" in job else True


def test_the_workflow_runs_on_the_merge_queue():
    assert _workflow()[True]["merge_group"] == {"types": ["checks_requested"]}


def test_the_listed_jobs_exist():
    assert set(_workflow()["jobs"]) >= RUN_IN_QUEUE


@pytest.mark.parametrize("name", sorted(RUN_IN_QUEUE))
def test_the_required_checks_and_their_shards_run_in_the_queue(name):
    assert runs_in_queue(_workflow()["jobs"][name])


def test_every_other_job_skips_in_the_queue():
    """The checks of a PR's own diff (test integrity, bug fix test, mutation,
    smoke) passed on the PR and read its base ref; the coverage upload and the
    path-filtered widget / browser jobs are not needed there; the slow, heavy
    and validation suites run on the push to main. A new job skips in the queue
    unless it is added to ``RUN_IN_QUEUE``."""
    jobs = _workflow()["jobs"]
    running = sorted(n for n in set(jobs) - RUN_IN_QUEUE if runs_in_queue(jobs[n]))
    assert running == []


def test_fast_gate_passes_the_checks_that_skip_in_the_queue():
    """``fast gate`` needs the PR-only checks; a skipped one must count as a pass,
    or every queued PR fails the required check."""
    gate = _workflow()["jobs"]["fast-gate"]
    assert {"test-integrity", "bug-fix-test", "mutation"} <= set(gate["needs"])
    script = gate["steps"][0]["run"]
    assert '[ "$result" != "skipped" ]' in script


def test_fast_gate_requires_ruff_and_pyright_and_reports_every_job_it_needs():
    """``fast gate`` is the one required check, so ruff and pyright block a merge
    only through it; and a job in its ``needs`` that its script does not read
    would run without being able to fail the gate."""
    gate = _workflow()["jobs"]["fast-gate"]
    assert {"lint", "typecheck"} <= set(gate["needs"])
    script = gate["steps"][0]["run"]
    unread = [
        job for job in gate["needs"] if f'"{job}=${{{{ needs.{job}.result }}}}"' not in script
    ]
    assert unread == []


@pytest.mark.parametrize(
    ("expr", "value"),
    [
        ("github.event_name != 'push' && github.event.action != 'opened'", True),
        ("github.event_name == 'pull_request' || github.event_name == 'push'", False),
        ("always() && !(github.event_name == 'merge_group')", False),
        ("contains(github.event.pull_request.labels.*.name, 'full-ci') || true", None),
    ],
)
def test_the_evaluator(expr, value):
    if value is None:
        with pytest.raises(ValueError, match="unknown term 'true'"):
            evaluate(expr, CONTEXT)
    else:
        assert evaluate(expr, CONTEXT) is value
