"""No CI job prints the stack of a running test on a Python where that can crash it.

``faulthandler_timeout`` prints every thread's stack once a test runs past the
limit. On Python 3.12 the printing thread reads the running one's frames while
they change, and can end the process with a segmentation fault, which reads as a
failure of whichever test was running. 3.13 and newer survive it.
"""

from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
SAFE = (3, 13)


def _versions(job):
    """The Python versions ``job`` sets up, a matrix expanded."""
    for step in job.get("steps", ()):
        version = step.get("with", {}).get("python-version")
        if version == "${{ matrix.python-version }}":
            yield from job["strategy"]["matrix"]["python-version"]
        elif version is not None:
            yield version


def _dumping_jobs():
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for name, job in yaml.safe_load(path.read_text())["jobs"].items():
            if any("faulthandler_timeout" in step.get("run", "") for step in job.get("steps", ())):
                yield pytest.param(job, id=f"{path.stem}/{name}")


JOBS = list(_dumping_jobs())


def test_the_integration_job_is_found():
    assert "ci/integration" in {p.id for p in JOBS}


@pytest.mark.parametrize("job", JOBS)
def test_a_job_that_prints_stacks_runs_on_a_python_that_survives_it(job):
    versions = [tuple(map(int, v.split("."))) for v in _versions(job)]
    assert versions
    assert min(versions) >= SAFE
