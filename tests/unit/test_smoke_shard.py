"""The choice of the pull request smoke job's shard (``scripts/smoke_shard.py``)."""

import json
from pathlib import Path

import pytest
import yaml

from tests.script_repo import load_script

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def smoke():
    return load_script("smoke_shard")


def test_the_fewest_shards_within_the_target(smoke):
    """Ten tests of 60 s: at most three in 200 s, so four shards (3, 3, 3, 1)."""
    ids = [f"t::{k}" for k in range(10)]
    shards = smoke.choose_shards(ids, dict.fromkeys(ids, 60.0), target=200.0)
    assert shards == [(3, 180.0), (3, 180.0), (3, 180.0), (1, 60.0)]


def test_more_tests_make_more_shards_not_longer_ones(smoke):
    few = [f"t::{k}" for k in range(50)]
    many = [f"t::{k}" for k in range(500)]
    durations = dict.fromkeys(many, 30.0)
    small, large = (smoke.choose_shards(i, durations) for i in (few, many))
    assert len(large) > len(small)
    assert max(seconds for _, seconds in large) <= smoke.TARGET


def test_a_test_with_no_recorded_time_counts_as_the_average(smoke):
    shards = smoke.choose_shards(["t::a", "t::b", "t::new"], {"t::a": 50.0, "t::b": 70.0}, 1e3)
    assert shards == [(3, 180.0)]


def test_the_rotation_covers_every_shard_with_tests_and_no_empty_one(smoke):
    """A long last test fills its shard early, which leaves the ones after it empty."""
    ids = [f"t::{k}" for k in range(6)]
    durations = dict.fromkeys(ids, 10.0) | {"t::0": 100.0}
    shards = smoke.predicted_shards(ids, durations, 5)
    filled = [k for k, (tests, _) in enumerate(shards, start=1) if tests]
    assert len(filled) < 5  # there is an empty shard to avoid
    assert sorted(smoke.pick_group(shards, n) for n in range(100, 100 + len(filled))) == filled


def test_a_single_test_over_the_target_is_named(smoke):
    with pytest.raises(ValueError, match=r"t::long, is recorded at 15\.0 min"):
        smoke.choose_shards(["t::a", "t::long"], {"t::a": 1.0, "t::long": 900.0})


def test_a_test_over_the_target_is_found_without_trying_every_split(smoke, monkeypatch):
    """With the thousands of recorded tests, trying each split took over ten minutes."""
    tried = []
    monkeypatch.setattr(smoke, "predicted_shards", lambda *a: tried.append(a) or [(1, 900.0)])
    with pytest.raises(ValueError, match="t::long"):
        smoke.choose_shards(["t::a", "t::long"], {"t::long": 900.0})
    assert tried == []


def test_no_collected_test_is_an_error(smoke):
    with pytest.raises(ValueError, match="collected no test"):
        smoke.choose_shards([], {})


def test_the_output_is_what_the_workflow_reads(smoke, monkeypatch, capsys):
    """``splits`` and ``group`` lines on standard output, from the repository's own
    durations; the collection is replaced by the recorded node ids, without the
    validation tests, which the job does not run and which can be longer."""
    recorded = json.loads((ROOT / ".test_durations").read_text())
    ids = [i for i in recorded if not i.startswith("tests/validation/")]
    asked = []
    monkeypatch.setattr(smoke, "collected_ids", lambda *a: asked.append(a) or ids)
    assert smoke.main(["--markers", "slow", "--run-number", "7"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert asked == [("slow", ROOT, ["tests"])]
    values = dict(line.split("=") for line in out)
    assert list(values) == ["splits", "group"]
    assert int(values["group"]) == 8  # the eighth of the shards, none of the first being empty
    assert int(values["splits"]) == len(
        smoke.choose_shards(ids, json.loads((ROOT / ".test_durations").read_text()))
    )


def test_the_target_leaves_room_under_the_job_limit(smoke):
    """The job runs the shard the script chose, and its limit leaves room for one
    that takes twice its predicted time (1.9 times has been seen) and for 2 min of set-up."""
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    job = workflow["jobs"]["smoke"]
    assert job["timeout-minutes"] * 60 >= 2 * smoke.TARGET + 120
    runs = [step.get("run", "") for step in job["steps"]]
    assert sum('smoke_shard.py --markers "$SMOKE_MARKERS"' in r for r in runs) == 1
    (pytest_run,) = [r for r in runs if r.startswith("pytest ")]
    assert '-m "$SMOKE_MARKERS"' in pytest_run
    for name in ("splits", "group"):
        assert f"--{name} ${{{{ steps.shard.outputs.{name} }}}}" in pytest_run
