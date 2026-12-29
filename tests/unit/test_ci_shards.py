"""Every sharded job runs each of its shards.

A job splits its tests with ``pytest --splits N --group g`` over a matrix of
groups. The two are written apart, and a matrix shorter than ``--splits`` drops
tests without failing anything. The slow and validation suites take both from the
``shards`` job, which works them out from the recorded times.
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
        "ci-integration-all", "ci-heavy-all", "ci-refresh-durations-all", "nightly-tests-slow", "nightly-tests-integration",
    }  # fmt: skip


@pytest.mark.parametrize(("splits", "groups", "name"), SHARDED)
def test_the_matrix_holds_every_shard_and_the_name_says_how_many(splits, groups, name):
    assert groups == list(range(1, splits + 1))
    total = re.search(r"matrix\.group \}\}/(\d+)", name)
    assert total is None or int(total.group(1)) == splits


def _written_out():
    """``(splits, groups)`` of each job whose matrix entries write the whole split,
    ``select: tests/integration --splits N --group g``."""
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for name, job in yaml.safe_load(path.read_text())["jobs"].items():
            matrix = job.get("strategy", {}).get("matrix", {})
            rows = matrix.get("include", ()) if isinstance(matrix, dict) else ()
            found = [
                re.search(r"--splits (\d+) --group (\d+)", row["select"]) for row in rows if "select" in row
            ]
            written = [(int(m[1]), int(m[2])) for m in found if m]
            if written:
                yield pytest.param(written, id=f"{path.stem}-{name}")


WRITTEN_OUT = list(_written_out())


def test_the_jobs_that_write_their_split_out_are_found():
    assert {p.id for p in WRITTEN_OUT} >= {
        "ci-refresh-fast-durations", "weekly-latest-deps", "weekly-lowest-deps",
    }  # fmt: skip


@pytest.mark.parametrize("written", WRITTEN_OUT)
def test_a_split_that_is_written_out_has_every_group(written):
    (splits,) = {n for n, _ in written}
    assert [group for _, group in written] == list(range(1, splits + 1))


@pytest.mark.parametrize(("suite", "markers"), [("slow", "SLOW_MARKERS"), ("validation", "VALIDATION_MARKERS")])
def test_a_counted_suite_runs_the_shards_counted_for_it(suite, markers):
    """The matrix, ``--splits`` and the name all come from the count for this suite,
    which is of the tests it runs, and the count is made whenever the suite runs."""
    jobs = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]
    job, count = jobs[suite], jobs["shards"]
    splits = f"${{{{ needs.shards.outputs.{suite}-splits }}}}"
    assert job["needs"] == "shards"
    assert job["if"] == count["if"]
    assert job["strategy"]["matrix"]["group"] == f"${{{{ fromJSON(needs.shards.outputs.{suite}-groups) }}}}"
    assert job["name"].endswith(f"shard ${{{{ matrix.group }}}}/{splits})")
    (run,) = [s["run"] for s in job["steps"] if s.get("run", "").startswith("pytest ")]
    assert f'-m "${markers}"' in run
    assert f"--splits {splits} --group ${{{{ matrix.group }}}}" in run

    (step,) = [s for s in count["steps"] if s.get("id") == suite]
    assert f'smoke_shard.py --all --markers "${markers}"' in step["run"]
    for output in ("splits", "groups"):
        assert count["outputs"][f"{suite}-{output}"] == f"${{{{ steps.{suite}.outputs.{output} }}}}"
