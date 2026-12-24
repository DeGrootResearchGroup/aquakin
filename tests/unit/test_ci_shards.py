"""Every sharded job runs each of its shards.

A job splits its tests with ``pytest --splits N --group g`` over a matrix of
groups. The two are written apart, and a matrix shorter than ``--splits`` drops
tests without failing anything.
"""

import re
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def _sharded():
    """``(workflow, job, splits, groups, name)`` of each step split over the matrix's groups."""
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for name, job in yaml.safe_load(path.read_text())["jobs"].items():
            for step in job.get("steps", ()):
                for splits in re.findall(r"--splits (\d+)\s+--group \$\{\{ matrix\.group", step.get("run", "")):
                    matrix = job["strategy"]["matrix"]
                    tier = re.search(r"matrix\.tier == '(\w+)'", step.get("if", ""))
                    groups = matrix.get("group") or [
                        entry["group"] for entry in matrix["include"] if entry["tier"] == tier.group(1)
                    ]
                    yield pytest.param(
                        int(splits), groups, job["name"], id=f"{path.stem}-{name}-{tier.group(1) if tier else 'all'}"
                    )


SHARDED = list(_sharded())


def test_the_sharded_jobs_are_found():
    assert {p.id for p in SHARDED} >= {
        "ci-integration-all", "ci-slow-all", "ci-heavy-all", "ci-validation-all",
        "ci-refresh-durations-all", "nightly-tests-slow", "nightly-tests-integration",
    }  # fmt: skip


@pytest.mark.parametrize(("splits", "groups", "name"), SHARDED)
def test_the_matrix_holds_every_shard_and_the_name_says_how_many(splits, groups, name):
    assert groups == list(range(1, splits + 1))
    total = re.search(r"matrix\.group \}\}/(\d+)", name)
    assert total is None or int(total.group(1)) == splits
