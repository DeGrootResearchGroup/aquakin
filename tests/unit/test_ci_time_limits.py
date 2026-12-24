"""A test job that runs out of time fails; it is not merely cancelled.

GitHub concludes a job that passes its own ``timeout-minutes`` as ``cancelled``,
which reads like a superseded run and notifies nobody; a step that passes its
limit fails its job. So a step that runs tests outside ``fast gate``, which fails
on a cancelled job itself, must reach its own limit before the job's.
"""

import re
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
#: Jobs whose cut-off run is no silent failure on ``main``: job -> why.
EXEMPT = {
    "smoke": "runs on pull requests only",
    "docs": "its test step takes seconds",
}
#: Minutes a job needs around its test step: the checkout and the install before
#: it, the upload or the report after it.
AROUND = 5

#: Not an install that lists ``pytest pytest-xdist ...``.
_RUNS_TESTS = re.compile(r"^\s*(?:python -m )?pytest (?!pytest-)|run_scripts\.py", re.M)


def _test_steps():
    """``(step, job)`` of each step the rule covers."""
    for path in sorted(WORKFLOWS.glob("*.yml")):
        jobs = yaml.safe_load(path.read_text())["jobs"]
        gated = jobs.get("fast-gate", {}).get("needs", ())
        for name, job in jobs.items():
            if name in gated or name in EXEMPT:
                continue
            for step in job.get("steps", ()):
                if _RUNS_TESTS.search(step.get("run", "")):
                    yield pytest.param(step, job, id=f"{path.stem}/{name}/{step['name']}")


STEPS = list(_test_steps())


def test_the_long_suites_steps_are_found():
    found = {p.id.rsplit("/", 1)[0] for p in STEPS}
    assert found >= {
        "ci/slow", "ci/heavy", "ci/validation", "ci/docs-examples-slow", "ci/refresh-durations",
        "nightly/tests", "weekly/latest-deps", "weekly/lowest-deps", "script-runs/run",
    }  # fmt: skip


@pytest.mark.parametrize(("step", "job"), STEPS)
def test_the_step_reaches_its_limit_before_the_job(step, job):
    assert "timeout-minutes" in step, "a job cut off by its own limit is cancelled, not failed"
    assert step["timeout-minutes"] + AROUND <= job["timeout-minutes"]
