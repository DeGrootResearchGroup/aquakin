"""Mutation testing: the surviving mutants of each module may only decrease.

Coverage shows a line ran; it does not show that any test would notice the line
being wrong. A mutation tester changes the code in small ways -- ``<`` to
``<=``, ``+`` to ``-``, a constant to another, a call's argument to ``None`` --
runs the tests that cover each change, and reports the changes ("mutants") no
test failed on. A surviving mutant is a behaviour the suite does not pin.

``mutmut`` (configured under ``[tool.mutmut]`` in ``pyproject.toml``: which
modules are mutated and which tests are run) does the mutating. This script
reads its results and holds the line, as a ratchet like the ``RECORDED``
tables under ``tests/unit/``:

- a module's **unkilled** mutants (``survived``, ``no tests``, ``suspicious``,
  ``skipped``) may not exceed its entry in ``RECORDED``, and an entry must be
  lowered when the module improves;
- a ``timeout`` counts as killed (the change made the code loop), as does a
  ``segfault`` or a ``caught by type check``; but a module where more than
  ``TIMEOUT_SHARE`` of the mutants timed out is an error. A worker that hangs
  (one forked after JAX started, which ``[tool.mutmut]`` exists to prevent) is
  stopped by the wall-clock limit and reported as a timeout, so a flood of
  timeouts means hung workers counted as kills, not mutants that looped;
- a mutant still ``not checked`` means the run did not finish, which is an error.

Kill a survivor with a test that checks the behaviour it changed. A mutant no
test could kill (an equivalent change, such as a different but unused default)
is marked in the source with ``# pragma: no mutate`` and the reason after it.

A whole run takes about 7 minutes on 4 cores, so a pull request mutates only
what it can have changed: ``--select BASE`` names the configured modules whose
source, or a package module they import, the branch changed since its merge base
with ``BASE``, or all of them when it changed anything in ``ALWAYS`` (the
configuration, this script, the shared test setup, the shipped models) or a test
the configuration runs. ``--modules`` then checks only those, and fails when
one of them has no results at all. A push to ``main`` mutates every module
(``--list``), so what a selection misses shows there rather than on a later,
unrelated pull request.

Usage::

    mutmut run                       # every configured module; writes mutants/
    mutmut run "aquakin.core.lexer.*"  # one module
    python scripts/check_mutants.py [--modules aquakin.core.lexer ...]
    python scripts/check_mutants.py --select origin/main
    python scripts/check_mutants.py --list   # every configured module
    mutmut show <mutant name>        # the diff of one survivor
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path

from _test_changes import changed_files, merge_base

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from tests.ratchet import ratchet_problems  # noqa: E402 - needs the repository root on sys.path

#: The statuses that mean no test noticed the mutant.
UNKILLED = {"survived", "no tests", "suspicious", "skipped"}
#: The statuses that mean a test (or the interpreter) noticed it.
KILLED = {"killed", "timeout", "segfault", "caught by type check"}

# Pre-existing debt: module -> unkilled mutants. Lower an entry when you kill
# some; delete it at 0. Never raise one: write the test instead.
RECORDED: dict[str, int] = {
    "aquakin.core.precedence": 1,
    "aquakin.plant.control_law": 1,
    "aquakin.plant.measures": 29,
}


#: Changes that can change any module's result: a path, or a folder ending in
#: ``/`` (the shipped models, which the channel tests measure).
ALWAYS = (
    "pyproject.toml",
    "constraints.txt",
    "scripts/check_mutants.py",
    "conftest.py",
    "tests/conftest.py",
    "tests/helpers.py",
    "tests/mutation_gc.py",
    "tests/mutation_order.py",
    "tests/mutation_memory.py",
    "aquakin/models/",
)


def configuration(root: Path = ROOT) -> dict:
    """The ``[tool.mutmut]`` table of ``pyproject.toml``."""
    with open(root / "pyproject.toml", "rb") as fh:
        return tomllib.load(fh)["tool"]["mutmut"]


def module_name(path: str) -> str:
    """The dotted module of a source path: ``aquakin/core/lexer.py`` -> ``aquakin.core.lexer``."""
    return path.removesuffix(".py").replace("/", ".")


def _is_always(path: str) -> bool:
    return any(path == a or (a.endswith("/") and path.startswith(a)) for a in ALWAYS)


def imported_files(path: str, root: Path = ROOT) -> set[str]:
    """
    The package files the module at ``path`` imports, one level deep.

    Parameters
    ----------
    path : str
        A repository-relative source path (``aquakin/plant/measures.py``).
    root : pathlib.Path
        The repository folder.

    Returns
    -------
    set of str
        Repository-relative paths of the ``aquakin`` modules and package
        ``__init__.py`` files that exist, for every import in the file
        (function-level ones included; relative ones resolved).
    """
    package = module_name(path).split(".")[:-1]
    names = set()
    for node in ast.walk(ast.parse((root / path).read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            module = ".".join([*base, *(node.module or "").split(".")]).strip(".")
            names.add(module)
            names.update(f"{module}.{alias.name}" for alias in node.names)
    files = set()
    for name in names:
        if name.split(".")[0] != "aquakin":
            continue
        stem = name.replace(".", "/")
        files.update(p for p in (f"{stem}.py", f"{stem}/__init__.py") if (root / p).is_file())
    return files - {path}


def selected_modules(changed: list[str], config: dict, root: Path = ROOT) -> list[str]:
    """
    The configured modules a change can have altered the result of.

    Parameters
    ----------
    changed : list of str
        The repository-relative paths the branch changed.
    config : dict
        The ``[tool.mutmut]`` table.
    root : pathlib.Path
        The repository folder, whose sources are read for their imports.

    Returns
    -------
    list of str
        Every configured module when a changed path is in ``ALWAYS`` or is a
        test the configuration runs; otherwise the configured modules whose
        source, or a package module they import, changed. Sorted.
    """
    sources = config["source_paths"]
    tests = {t.split("::")[0] for t in config.get("pytest_add_cli_args_test_selection", [])}
    if any(_is_always(path) or path in tests for path in changed):
        return sorted(module_name(p) for p in sources)
    changed_set = set(changed)
    return sorted(
        module_name(p)
        for p in sources
        if p in changed_set or imported_files(p, root) & changed_set
    )


def parse_results(text: str) -> dict[str, Counter]:
    """
    Each module's mutants by status, from ``mutmut results --all true``.

    Parameters
    ----------
    text : str
        The command's output: one ``<mutant name>: <status>`` line per mutant,
        the name being ``<module>.<function>__mutmut_<n>``.

    Returns
    -------
    dict of str to collections.Counter
        Dotted module name -> status -> number of mutants.
    """
    by_module: dict[str, Counter] = {}
    for line in text.splitlines():
        name, sep, status = line.strip().rpartition(": ")
        if not sep or "__mutmut_" not in name:
            continue
        module = name.rsplit(".", 1)[0]
        by_module.setdefault(module, Counter())[status] += 1
    return by_module


def unkilled_counts(by_module: dict[str, Counter]) -> dict[str, int]:
    """Module -> number of unkilled mutants, nonzero only."""
    counts = {m: sum(c[s] for s in UNKILLED) for m, c in by_module.items()}
    return {m: n for m, n in counts.items() if n}


#: The share of a module's mutants that may time out before the run is
#: refused as hung workers rather than looping mutants. A healthy run times out
#: on about 2% (an index that stops advancing); the run that hung timed out on
#: about half.
TIMEOUT_SHARE = 0.15


def hung_modules(by_module: dict[str, Counter], share: float = TIMEOUT_SHARE) -> list[str]:
    """The modules where more than ``share`` of the mutants timed out, sorted."""
    return sorted(
        m for m, c in by_module.items() if c["timeout"] > share * sum(c.values())
    )


def unfinished(by_module: dict[str, Counter]) -> list[str]:
    """The modules with a mutant whose status is neither killed nor unkilled."""
    known = UNKILLED | KILLED
    return sorted(m for m, c in by_module.items() if set(c) - known)


def _too_many(path: str, now: int, allowed: int) -> str:
    return (
        f"{path} has {now} mutants no test kills, {now - allowed} more than its "
        f"recorded {allowed}. List them with `mutmut results`, read one with "
        "`mutmut show <name>`, and write the test that fails on it."
    )


def mutant_problems(counts: dict[str, int], recorded: dict[str, int]) -> list[str]:
    """Messages for modules over their recorded count, or with a stale entry."""
    return ratchet_problems(
        counts, recorded, table=f"RECORDED in {Path(__file__).name}", too_many=_too_many
    )


def summary(by_module: dict[str, Counter]) -> str:
    """One line per module: mutants, killed, unkilled, and any not yet checked."""
    rows = []
    for module, c in sorted(by_module.items()):
        total = sum(c.values())
        killed = sum(c[s] for s in KILLED)
        unkilled = sum(c[s] for s in UNKILLED)
        row = f"{module}: {total} mutants, {killed} killed ({c['timeout']} timed out), {unkilled} unkilled"
        unchecked = total - killed - unkilled
        rows.append(row + (f", {unchecked} not checked" if unchecked else ""))
    return "\n".join(rows)


#: mutmut's measurements of the selected tests, written by its stats run.
STATS = ROOT / "mutants" / "mutmut-stats.json"

#: A selected test slower than this (seconds) is reported. mutmut stops a
#: mutant after ``timeout_multiplier`` times the summed time of the tests that
#: cover its function, and nearly every selected test covers the tokenizer, so
#: one slow test lengthens every looping mutant's run. The slowest on ``main``
#: takes about 1 s; the 3 s test that made the run hang (#1396) is reported.
SLOW_TEST = 2.0


def slow_tests(durations: dict[str, float], limit: float = SLOW_TEST) -> list[tuple[str, float]]:
    """
    The tests that took longer than ``limit``, slowest first.

    Parameters
    ----------
    durations : dict of str to float
        Test node id -> seconds, the ``duration_by_test`` of mutmut's stats.
    limit : float
        The duration in seconds above which a test is reported.

    Returns
    -------
    list of (str, float)
        Node id and duration of each slow test, slowest first.
    """
    slow = [(test, t) for test, t in durations.items() if t > limit]
    return sorted(slow, key=lambda item: (-item[1], item[0]))


def slow_test_warnings(stats: Path) -> list[str]:
    """
    A warning for each slow selected test, from mutmut's stats file.

    Parameters
    ----------
    stats : pathlib.Path
        ``mutmut-stats.json``; nothing is reported when it does not exist
        (results read from a saved listing, without a run).

    Returns
    -------
    list of str
        One line per test over :data:`SLOW_TEST`, prefixed for a GitHub Actions
        annotation when run there, so it shows on the pull request.
    """
    if not stats.is_file():
        return []
    durations = json.loads(stats.read_text())["duration_by_test"]
    prefix = "::warning::" if os.environ.get("GITHUB_ACTIONS") == "true" else "warning: "
    return [
        f"{prefix}{test} takes {t:.1f} s, over {SLOW_TEST:g} s; the mutation run "
        "repeats it for every mutant of each function it covers, and lengthens the "
        "time limit of each: make it faster or move it out of "
        "pytest_add_cli_args_test_selection."
        for test, t in slow_tests(durations)
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--results", type=Path, help="a saved `mutmut results --all true` output (default: run it)"
    )
    parser.add_argument("--modules", nargs="*", help="check only these dotted modules")
    parser.add_argument(
        "--select", metavar="BASE", help="print the modules to mutate for changes since BASE, and stop"
    )
    parser.add_argument("--list", action="store_true", help="print every configured module, and stop")
    parser.add_argument(
        "--stats", type=Path, default=STATS, help="mutmut's stats file, for the slow-test warning"
    )
    args = parser.parse_args(argv)
    if args.list:
        print(" ".join(sorted(module_name(p) for p in configuration()["source_paths"])))
        return 0
    if args.select:
        changed = list(changed_files(merge_base(args.select, cwd=ROOT), cwd=ROOT))
        print(" ".join(selected_modules(changed, configuration())))
        return 0
    if args.results is not None:
        text = args.results.read_text()
    else:
        command = ["mutmut", "results", "--all", "true"]
        text = subprocess.run(command, capture_output=True, text=True, check=True, cwd=ROOT).stdout
    by_module = parse_results(text)
    if args.modules is not None:
        by_module = {m: c for m, c in by_module.items() if m in args.modules}
    if not by_module:
        print("No mutmut results: run `mutmut run` first.")
        return 1
    print(summary(by_module))
    for warning in slow_test_warnings(args.stats):
        print(warning)
    problems = [
        f"{m} was selected but mutmut reported no mutants for it: check the module "
        "name and that the run mutated it."
        for m in sorted(set(args.modules or ())) if m not in by_module
    ]
    problems += [
        f"{m} has mutants that were not checked: the run did not finish."
        for m in unfinished(by_module)
    ]
    problems += [
        f"{m}: more than {TIMEOUT_SHARE:.0%} of its mutants timed out, which is workers "
        "hanging, not mutants looping; see process_isolation in [tool.mutmut]."
        for m in hung_modules(by_module)
    ]
    recorded = RECORDED if args.modules is None else {m: n for m, n in RECORDED.items() if m in args.modules}
    problems += mutant_problems(unkilled_counts(by_module), recorded)
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
