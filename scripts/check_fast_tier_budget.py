"""Check that no fast-tier test is recorded over its time budget.

The fast tier is the merge gate, sharded by the durations CI records in
``.test_durations``. A test that runs for close to a minute there unbalances its
shard, and several did enough to trip the memory watchdog (``docs/ci.md``).
``.claude/rules/tests.md`` asks for a reason for a fast-tier test over about
10 s; this script turns the clear cases into a ratchet, as
``tests/unit/test_size_limits.py`` does for rule files:

- a fast-tier test recorded over ``BUDGET`` seconds in this refresh and in the
  previous one (``--previous``) fails, unless it is listed in ``RECORDED``;
- a listed test may not grow past ``GROWTH`` times its recorded time;
- a listed test that has dropped under ``RELEASE`` seconds, or that is no
  longer a recorded fast-tier test, must be removed from the list.

It also lists, without failing, the ``slow`` tests recorded under ``CHEAP``
seconds: candidates to move into the fast tier, where every PR runs them. A
recorded time is the test's own, so one that reads a module fixture may look
cheap only because an earlier test paid for the fixture; whoever reads the list
decides.

**It must run against freshly recorded durations.** A recorded time belongs
to the code that produced it: a test moved from ``slow`` to the fast tier keeps
its slow-tier time until the next refresh, so on an ordinary PR the check would
fail on work that had just made a test faster. CI therefore runs it in the
weekly ``commit-durations`` job, right after the shards' fresh times are merged
and on the same commit they measured, not in the fast gate. The margins (listing
tests from 25 s, releasing them only under 20 s, allowing 1.5x growth) keep
week-to-week runner noise from flipping the result.

**A new overrun must show in two refreshes running.** One refresh is not enough
to judge a test by: two refreshes of the same commit, hours apart, recorded a
module 40 % apart (the hosted runners' speed varies), and a module fixture's
set-up is recorded against whichever of its tests a worker runs first, so the
test that carries it changes from run to run. A test over the budget in this
refresh only is listed, without failing, and fails if the next refresh records
it over again. CI passes the durations the refresh replaces as ``--previous``;
without it the one file is judged alone.

The fast tier is what pytest collects from ``tests/unit`` and
``tests/integration`` under the merge gate's marker expression, so a test
marked ``slow`` (directly, by module, or through a slow plant fixture in
``tests/conftest.py``) is never counted. ``tests/ui`` runs as its own unsharded
job and is not recorded in ``.test_durations``.

Usage::

    python scripts/check_fast_tier_budget.py [--durations .test_durations]
        [--previous OLD_DURATIONS]

Exits 1 and prints one line per problem when the budget is broken.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUDGET = 30.0
RELEASE = 20.0
GROWTH = 1.5
FAST_TIER = ("tests/unit", "tests/integration")
FAST_MARKERS = "not validation and not slow"
SLOW_MARKERS = "slow and not validation"
CHEAP = 5.0

# Fast-tier tests recorded at or near the budget: node id -> recorded seconds.
# Move a test to ``slow``, shrink it, or share its compiled work through a
# fixture, then delete its entry. Never add an entry to make a failure pass
# without saying why in the PR.
RECORDED = {
    "tests/integration/test_a2o.py::test_asm2d_grad_flows": 29.0,
}

ADVICE = (
    "Mark it `slow` (keeping a small fast-tier test of the same code path, "
    ".claude/rules/tests.md), shrink it (the single-CSTR plant, fewer saves), "
    "or share its compiled solve through a module or session fixture."
)


def collected_ids(markers: str, root: Path = ROOT, paths: Sequence[str] = FAST_TIER) -> list[str]:
    """The node ids pytest collects from ``paths`` under ``markers``, in collection order."""
    out = subprocess.run(
        [sys.executable, "-m", "pytest", *paths, "-m", markers]
        + ["--collect-only", "-q", "-p", "no:cacheprovider"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [line.strip() for line in out.splitlines() if "::" in line]


def fast_tier_ids(root: Path = ROOT, paths: Sequence[str] = FAST_TIER) -> set[str]:
    """The node ids pytest collects for the sharded fast tier (from ``paths``, a
    part of it, when given: collecting all of it takes about half a minute)."""
    return set(collected_ids(FAST_MARKERS, root, paths))


def slow_tier_ids(root: Path = ROOT) -> set[str]:
    """The ``slow`` node ids in the fast tier's directories (validation excluded)."""
    return set(collected_ids(SLOW_MARKERS, root))


def cheap_slow_tests(durations: dict[str, float], slow_ids: set[str]) -> list[str]:
    """
    Lines naming the ``slow`` tests recorded under ``CHEAP`` seconds, cheapest first.

    Parameters
    ----------
    durations : dict of str to float
        Recorded seconds per node id (``.test_durations``).
    slow_ids : set of str
        The node ids marked ``slow``.

    Returns
    -------
    list of str
    """
    cheap = sorted((v, k) for k, v in durations.items() if k in slow_ids and v < CHEAP)
    return [f"{node} is marked slow but recorded at {seconds:.1f} s" for seconds, node in cheap]


def _over_budget(
    durations: dict[str, float], fast_ids: set[str], recorded: dict[str, float]
) -> dict[str, float]:
    """The unlisted fast-tier tests recorded over ``BUDGET``, with their seconds."""
    return {
        k: v for k, v in durations.items() if k in fast_ids and k not in recorded and v > BUDGET
    }


def single_refresh_overruns(
    durations: dict[str, float],
    fast_ids: set[str],
    recorded: dict[str, float],
    previous: dict[str, float],
) -> list[str]:
    """
    Lines naming the tests over the budget in this refresh but not the previous one.

    Parameters
    ----------
    durations : dict of str to float
        This refresh's seconds per node id.
    fast_ids : set of str
        The node ids in the fast tier.
    recorded : dict of str to float
        The listed tests and their recorded seconds.
    previous : dict of str to float
        The seconds per node id of the refresh this one replaces.

    Returns
    -------
    list of str
    """
    return [
        f"{node} is recorded at {seconds:.1f} s, over the {BUDGET:.0f} s budget for the "
        f"first time (previously {_previously(previous, node)}); it fails if the next "
        "refresh records it over again"
        for node, seconds in sorted(_over_budget(durations, fast_ids, recorded).items())
        if previous.get(node, 0.0) <= BUDGET
    ]


def _previously(previous: dict[str, float], node: str) -> str:
    return f"{previous[node]:.1f} s" if node in previous else "not recorded"


def budget_problems(
    durations: dict[str, float],
    fast_ids: set[str],
    recorded: dict[str, float],
    previous: dict[str, float] | None = None,
) -> list[str]:
    """
    Messages for the fast-tier tests outside the budget, and stale entries.

    Parameters
    ----------
    durations : dict of str to float
        Recorded seconds per node id (``.test_durations``).
    fast_ids : set of str
        The node ids in the fast tier.
    recorded : dict of str to float
        The listed tests and their recorded seconds.
    previous : dict of str to float, optional
        The seconds per node id of the refresh ``durations`` replaces. An
        unlisted test fails only when it is over ``BUDGET`` in both. Omitted,
        ``durations`` is judged alone.

    Returns
    -------
    list of str
    """
    if previous is None:
        previous = durations
    fast = {k: v for k, v in durations.items() if k in fast_ids}
    problems = []
    for node, seconds in sorted(fast.items()):
        if node in recorded:
            ceiling = recorded[node] * GROWTH
            if seconds > ceiling:
                problems.append(
                    f"{node} is recorded at {seconds:.1f} s, past its ceiling of "
                    f"{ceiling:.1f} s ({GROWTH}x its listed {recorded[node]:.1f} s). {ADVICE}"
                )
            elif seconds < RELEASE:
                problems.append(
                    f"{node} is now recorded at {seconds:.1f} s, under {RELEASE:.0f} s: "
                    "delete its RECORDED entry in scripts/check_fast_tier_budget.py."
                )
        elif seconds > BUDGET and previous.get(node, 0.0) > BUDGET:
            problems.append(
                f"{node} is a fast-tier test recorded at {seconds:.1f} s, over the "
                f"{BUDGET:.0f} s budget (and at {previous[node]:.1f} s by the refresh "
                f"before). {ADVICE}"
            )
    problems += [
        f"{node} is listed in RECORDED but is not a recorded fast-tier test: "
        "delete its entry."
        for node in sorted(set(recorded) - set(fast))
    ]
    return problems


def main(argv: list[str] | None = None) -> int:
    """Check ``.test_durations`` against the budget; return the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--durations", type=Path, default=ROOT / ".test_durations")
    parser.add_argument(
        "--previous",
        type=Path,
        help="the durations this refresh replaces; a new overrun fails only if it is in both",
    )
    args = parser.parse_args(argv)
    durations = json.loads(args.durations.read_text())
    previous = json.loads(args.previous.read_text()) if args.previous else None
    fast_ids = fast_tier_ids()
    problems = budget_problems(durations, fast_ids, RECORDED, previous)
    # The advisories come first and the verdict last: the failure's issue quotes
    # the end of this output (scripts/weekly_issue.py).
    first = single_refresh_overruns(durations, fast_ids, RECORDED, previous or durations)
    if first:
        print(f"Advisory: {len(first)} fast-tier tests are over the budget in this refresh only.")
        for line in first:
            print(line)
        print()
    cheap = cheap_slow_tests(durations, slow_tier_ids())
    if cheap:
        print(
            f"Advisory: {len(cheap)} slow tests are recorded under {CHEAP:.0f} s. Consider "
            "moving each into the fast tier (unmark it, or give it a cheaper fixture); one "
            "that reads a module fixture may only look cheap because another test paid for it."
        )
        for line in cheap:
            print(line)
        print()
    for line in problems:
        print(line)
    if not problems:
        print(f"Every fast-tier test is within the {BUDGET:.0f} s budget or its recorded ceiling.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
