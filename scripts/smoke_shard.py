"""Work out how many shards CI splits its long suites into, from recorded times.

A fixed number of shards goes out of date: every slow test added makes each
shard longer, until one passes the job's time limit and is stopped with no test
failing. So the number is worked out here from the tests pytest collects and
their times in ``.test_durations``: the smallest at which no shard is predicted
to run past a target. pytest-split's own algorithm makes the prediction, so the
shards are the ones ``pytest --splits N --group g`` then runs.

Two callers. The slow and validation suites run every shard (``--all``), each
predicted within ``SUITE_TARGET``. A pull request's smoke job runs one shard of
the slow tests, a different one from run to run (``--run-number``), predicted
within ``TARGET``.

Both targets are less than half the time allowed because a shard can take much
longer than predicted. A slow runner has taken 1.5 times the recorded time, and
a long test too new to have one (pytest-split gives it the average) adds to
that: one shard with such a test took 1.9 times its prediction. Installing and
collecting take about 2 min more.

The algorithm fills the shards in order, so the last ones can be empty. Those are
left out: pytest fails when it has no test to run.

Usage::

    python scripts/smoke_shard.py --markers "slow and not heavy" --run-number 123
    python scripts/smoke_shard.py --markers "slow and not heavy" --all

Prints ``splits=N`` and then ``group=g`` or, for ``--all``, ``groups=[1, 2, ...]``
(counted from 1) for ``$GITHUB_OUTPUT``, and a line about the choice on standard
error.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import NamedTuple

from check_fast_tier_budget import ROOT, collected_ids
from pytest_split.algorithms import Algorithms

TARGET = 8 * 60.0
SUITE_TARGET = 20 * 60.0


class _Item(NamedTuple):
    """What pytest-split reads of a collected test."""

    nodeid: str


def predicted_shards(
    ids: Sequence[str], durations: dict[str, float], splits: int
) -> list[tuple[int, float]]:
    """
    The test count and predicted seconds of each shard, as pytest-split makes them.

    Parameters
    ----------
    ids : sequence of str
        The collected node ids, in collection order.
    durations : dict of str to float
        Recorded seconds per node id (``.test_durations``).
    splits : int
        The number of shards.

    Returns
    -------
    list of (int, float)
    """
    split = Algorithms["duration_based_chunks"].value
    groups = split(splits, [_Item(i) for i in ids], durations)
    return [(len(g.selected), g.duration) for g in groups]


def choose_shards(
    ids: Sequence[str], durations: dict[str, float], target: float = TARGET
) -> list[tuple[int, float]]:
    """
    The shards of the smallest split that keeps each one within ``target``.

    Parameters
    ----------
    ids : sequence of str
        The collected node ids, in collection order.
    durations : dict of str to float
        Recorded seconds per node id.
    target : float, optional
        The longest predicted shard allowed, in seconds.

    Returns
    -------
    list of (int, float)
        One ``(tests, seconds)`` pair per shard, the empty ones included.

    Raises
    ------
    ValueError
        If there are no tests, none has a recorded time, or one test alone is
        recorded over ``target``.
    """
    if not ids:
        raise ValueError("pytest collected no test under these markers")
    # pytest-split would count each as 1 s, which makes one shard of them all.
    if not any(i in durations for i in ids):
        raise ValueError("none of the collected tests has a time in .test_durations")
    longest = max(ids, key=lambda i: durations.get(i, 0.0))
    # Checked first: trying every split before saying so takes many minutes.
    if durations.get(longest, 0.0) <= target:
        for splits in range(1, len(ids) + 1):
            shards = predicted_shards(ids, durations, splits)
            if max(seconds for _, seconds in shards) <= target:
                return shards
    raise ValueError(
        f"no number of shards keeps each within {target / 60:.0f} min: the longest test, "
        f"{longest}, is recorded at {durations.get(longest, 0.0) / 60:.1f} min"
    )


def filled_groups(shards: Sequence[tuple[int, float]]) -> list[int]:
    """The shards (from 1) that have tests."""
    return [k for k, (tests, _) in enumerate(shards, start=1) if tests]


def pick_group(shards: Sequence[tuple[int, float]], run_number: int) -> int:
    """The shard (from 1) that run ``run_number`` gets, rotating over those with tests."""
    filled = filled_groups(shards)
    return filled[run_number % len(filled)]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--markers", required=True, help="the pytest -m expression")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--run-number", type=int, help="the workflow's run number: one shard, in turn")
    which.add_argument("--all", action="store_true", help="every shard, for a job matrix")
    args = parser.parse_args(argv)

    ids = collected_ids(args.markers, ROOT, ["tests"])
    durations = json.loads((ROOT / ".test_durations").read_text())
    if args.all:
        shards = choose_shards(ids, durations, SUITE_TARGET)
        print(
            f"{len(shards)} shards of {len(ids)} tests, the longest "
            f"{max(seconds for _, seconds in shards) / 60:.1f} min by their recorded times",
            file=sys.stderr,
        )
        print(f"splits={len(shards)}\ngroups={json.dumps(filled_groups(shards))}")
        return 0
    shards = choose_shards(ids, durations)
    group = pick_group(shards, args.run_number)
    tests, seconds = shards[group - 1]
    print(
        f"Slow shard {group}/{len(shards)}: {tests} of {len(ids)} tests, "
        f"{seconds / 60:.1f} min by their recorded times",
        file=sys.stderr,
    )
    print(f"splits={len(shards)}\ngroup={group}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
