"""The number of shards of CI's long suites (``scripts/smoke_shard.py``)."""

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
    assert sum('smoke_shard.py --markers "$SLOW_MARKERS"' in r for r in runs) == 1
    (pytest_run,) = [r for r in runs if r.startswith("pytest ")]
    assert '-m "$SLOW_MARKERS"' in pytest_run
    for name in ("splits", "group"):
        assert f"--{name} ${{{{ steps.shard.outputs.{name} }}}}" in pytest_run


def test_all_lists_every_shard_with_tests(smoke, monkeypatch, capsys):
    """``--all`` prints the matrix of a suite: its shards within ``SUITE_TARGET``,
    without the empty ones, on which pytest would fail."""
    ids = [f"t::{i}" for i in range(4)]
    monkeypatch.setattr(smoke, "collected_ids", lambda *a: ids)
    monkeypatch.setattr(smoke, "choose_shards", lambda i, d, target: [(3, target), (1, 5.0), (0, 0.0)])
    assert smoke.main(["--markers", "slow", "--all"]) == 0
    captured = capsys.readouterr()
    assert captured.out.splitlines() == ["splits=3", "groups=[1, 2]"]
    assert "the longest 20.0 min" in captured.err


@pytest.mark.parametrize(
    ("argv", "message"), [([], "is required"), (["--all", "--run-number", "3"], "not allowed with")]
)
def test_one_shard_or_all_of_them(smoke, capsys, argv, message):
    with pytest.raises(SystemExit, match="2"):
        smoke.main(["--markers", "slow", *argv])
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("suite", ["slow", "validation"])
def test_the_suite_target_leaves_room_for_a_slow_runner(smoke, suite):
    """A shard that takes twice its predicted time still ends within its step's limit."""
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    (step,) = [s for s in workflow["jobs"][suite]["steps"] if s.get("run", "").startswith("pytest ")]
    assert step["timeout-minutes"] * 60 >= 2 * smoke.SUITE_TARGET + 120


def test_the_recorded_tests_can_be_split_within_the_suite_target(smoke):
    """No recorded test is so long that the count fails, which would stop both suites."""
    recorded = json.loads((ROOT / ".test_durations").read_text())
    assert max(recorded.values()) <= smoke.SUITE_TARGET


def test_tests_without_any_recorded_time_are_an_error(smoke):
    """Not one shard of them all, which is what pytest-split's 1 s each would give."""
    with pytest.raises(ValueError, match="none of the collected tests has a time"):
        smoke.choose_shards(["t::a", "t::b"], {"t::other": 50.0})


def test_a_missing_durations_file_fails_the_count(smoke, monkeypatch, tmp_path):
    monkeypatch.setattr(smoke, "ROOT", tmp_path)
    monkeypatch.setattr(smoke, "collected_ids", lambda *a: ["t::a"])
    with pytest.raises(FileNotFoundError, match="test_durations"):
        smoke.main(["--markers", "slow", "--all"])


def test_a_failed_count_fails_its_step(smoke):
    """The script's output is taken by ``out=$(...)``, whose failure ends the step;
    in ``script | tee`` a failing script would pass."""
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    calls = [
        step for job in workflow["jobs"].values() for step in job["steps"]
        if "smoke_shard.py" in step.get("run", "")
    ]  # fmt: skip
    assert len(calls) == 3
    for step in calls:
        assert step["run"].startswith("out=$(python scripts/smoke_shard.py")
        assert "continue-on-error" not in step
