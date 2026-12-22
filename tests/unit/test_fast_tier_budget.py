"""The fast-tier time-budget check in ``scripts/check_fast_tier_budget.py``.

The check itself runs in CI's weekly ``commit-durations`` job, against freshly
recorded durations (the script's docstring says why it cannot run in the fast
gate). These tests pin its logic on synthetic data and its fast-tier collection
on the real suite.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "check_fast_tier_budget.py"


@pytest.fixture(scope="module")
def budget():
    """The script, imported as a module."""
    spec = importlib.util.spec_from_file_location("check_fast_tier_budget", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _files(node_ids):
    """The test files of ``node_ids`` that exist: collecting only those is enough
    to tell whether the ids are in the fast tier, in seconds rather than the
    half minute the whole tier takes."""
    root = Path(__file__).parents[2]
    return sorted({n.split("::")[0] for n in node_ids if (root / n.split("::")[0]).is_file()})


def test_budget_problems_ratchet(budget):
    durations = {
        "a::new_slow": budget.BUDGET + 1,
        "a::new_ok": budget.BUDGET - 1,
        "a::listed_ok": 40.0,
        "a::listed_grew": 61.0,
        "a::listed_fast_now": budget.RELEASE - 1,
        "a::marked_slow": 500.0,
    }
    fast_ids = set(durations) - {"a::marked_slow"}
    recorded = {
        "a::listed_ok": 35.0,
        "a::listed_grew": 40.0,
        "a::listed_fast_now": 26.0,
        "a::gone": 30.0,
    }
    problems = budget.budget_problems(durations, fast_ids, recorded)
    assert [p.split(" ")[0] for p in problems] == [
        "a::listed_fast_now",
        "a::listed_grew",
        "a::new_slow",
        "a::gone",
    ]
    assert "delete its RECORDED entry" in problems[0]
    assert "past its ceiling of 60.0 s" in problems[1]
    assert "over the 30 s budget" in problems[2]
    assert "not a recorded fast-tier test" in problems[3]


def test_cheap_slow_tests_lists_slow_tests_under_the_threshold(budget):
    durations = {
        "a::slow_cheap": budget.CHEAP - 1,
        "a::slow_cheaper": 0.5,
        "a::slow_costly": budget.CHEAP + 1,
        "a::fast_cheap": 0.1,
    }
    slow_ids = {"a::slow_cheap", "a::slow_cheaper", "a::slow_costly", "a::unrecorded"}
    assert budget.cheap_slow_tests(durations, slow_ids) == [
        "a::slow_cheaper is marked slow but recorded at 0.5 s",
        "a::slow_cheap is marked slow but recorded at 4.0 s",
    ]


def test_fast_tier_ids_follow_the_markers(budget):
    plain = "tests/integration/test_batch_simple.py::test_first_order_decay_matches_analytical"
    marked_slow = "tests/integration/test_calibrate.py::test_gauss_newton_laplace_matches_fd"
    collected_fast_ids = budget.fast_tier_ids(paths=_files([plain, marked_slow]))
    assert plain in collected_fast_ids
    assert marked_slow not in collected_fast_ids


def test_recorded_entries_are_fast_tier_tests(budget):
    """A RECORDED entry names a test that still exists in the fast tier.

    Unlike the budget itself this does not depend on recorded times, so it is
    safe in the fast gate, and a renamed or removed test is caught on its PR.
    """
    files = _files(budget.RECORDED)
    collected_fast_ids = budget.fast_tier_ids(paths=files) if files else set()
    stale = sorted(set(budget.RECORDED) - collected_fast_ids)
    assert not stale, f"delete these RECORDED entries, no such fast-tier test: {stale}"


def test_main_reports_and_exits_nonzero(budget, tmp_path, monkeypatch, capsys):
    node = "tests/x.py::test_y"
    slow = "tests/x.py::test_slow"
    monkeypatch.setattr(budget, "fast_tier_ids", lambda: {node})
    monkeypatch.setattr(budget, "slow_tier_ids", lambda: {slow})
    monkeypatch.setattr(budget, "RECORDED", {})
    path = tmp_path / "durations.json"

    path.write_text(json.dumps({node: budget.BUDGET + 5, slow: 60.0}))
    assert budget.main(["--durations", str(path)]) == 1
    out = capsys.readouterr().out
    assert "over the 30 s budget" in out
    assert "Advisory" not in out

    # A cheap slow test is listed, and does not fail the check.
    path.write_text(json.dumps({node: 1.0, slow: 0.5}))
    assert budget.main(["--durations", str(path)]) == 0
    out = capsys.readouterr().out
    assert "within the 30 s budget" in out
    assert "Advisory: 1 slow tests are recorded under 5 s" in out
    assert f"{slow} is marked slow but recorded at 0.5 s" in out

    # With both, the problems come last: the failure's issue quotes the end of
    # the output.
    path.write_text(json.dumps({node: budget.BUDGET + 5, slow: 0.5}))
    assert budget.main(["--durations", str(path)]) == 1
    out = capsys.readouterr().out
    assert "Advisory" in out
    assert "over the 30 s budget" in out.rstrip().splitlines()[-1]


def test_a_new_overrun_fails_only_when_the_previous_refresh_had_it_too(budget):
    over, under = budget.BUDGET + 4, budget.BUDGET - 4
    durations = {"a::twice": over, "a::once": over, "a::new": over, "a::recovered": under}
    previous = {"a::twice": over + 2, "a::once": under, "a::recovered": over}
    fast_ids = set(durations)
    problems = budget.budget_problems(durations, fast_ids, {}, previous)
    assert len(problems) == 1
    assert problems[0].startswith("a::twice is a fast-tier test recorded at 34.0 s")
    assert "(and at 36.0 s by the refresh before)" in problems[0]
    assert budget.single_refresh_overruns(durations, fast_ids, {}, previous) == [
        "a::new is recorded at 34.0 s, over the 30 s budget for the first time "
        "(previously not recorded); it fails if the next refresh records it over again",
        "a::once is recorded at 34.0 s, over the 30 s budget for the first time "
        "(previously 26.0 s); it fails if the next refresh records it over again",
    ]


def test_a_listed_test_is_judged_by_its_ceiling_whatever_the_previous_refresh(budget):
    durations = {"a::listed": 61.0}
    previous = {"a::listed": 20.0}
    recorded = {"a::listed": 40.0}
    problems = budget.budget_problems(durations, set(durations), recorded, previous)
    assert len(problems) == 1
    assert "past its ceiling of 60.0 s" in problems[0]
    assert budget.single_refresh_overruns(durations, set(durations), recorded, previous) == []


def test_main_reads_the_previous_refresh(budget, tmp_path, monkeypatch, capsys):
    node = "tests/x.py::test_y"
    monkeypatch.setattr(budget, "fast_tier_ids", lambda: {node})
    monkeypatch.setattr(budget, "slow_tier_ids", lambda: set())
    monkeypatch.setattr(budget, "RECORDED", {})
    path, old = tmp_path / "durations.json", tmp_path / "previous.json"
    path.write_text(json.dumps({node: budget.BUDGET + 5}))

    # Over in this refresh only: listed, and the check passes.
    old.write_text(json.dumps({node: budget.BUDGET - 5}))
    assert budget.main(["--durations", str(path), "--previous", str(old)]) == 0
    out = capsys.readouterr().out
    assert "Advisory: 1 fast-tier tests are over the budget in this refresh only." in out
    assert "for the first time (previously 25.0 s)" in out
    assert "within the 30 s budget" in out.rstrip().splitlines()[-1]

    # Over in both: it fails, and the verdict is still the last line.
    old.write_text(json.dumps({node: budget.BUDGET + 1}))
    assert budget.main(["--durations", str(path), "--previous", str(old)]) == 1
    out = capsys.readouterr().out
    assert "in this refresh only" not in out
    assert "over the 30 s budget (and at 31.0 s" in out.rstrip().splitlines()[-1]
