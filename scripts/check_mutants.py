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
  ``segfault`` or a ``caught by type check``;
- a mutant still ``not checked`` means the run did not finish, which is an error.

Kill a survivor with a test that checks the behaviour it changed. A mutant no
test could kill (an equivalent change, such as a different but unused default)
is marked in the source with ``# pragma: no mutate`` and the reason after it.

A whole run takes about 20 minutes on 4 cores, so a pull request mutates only
what it can have changed: ``--select BASE`` names the configured modules the
branch changed since its merge base with ``BASE``, or all of them when it
changed a test the configuration runs, the configuration itself or this script.
``--modules`` then checks only those.

Usage::

    mutmut run                       # every configured module; writes mutants/
    mutmut run "aquakin.core.lexer.*"  # one module
    python scripts/check_mutants.py [--modules aquakin.core.lexer ...]
    python scripts/check_mutants.py --select origin/main
    mutmut show <mutant name>        # the diff of one survivor
"""

from __future__ import annotations

import argparse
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
    "aquakin.plant.measures": 66,
}


#: Changes that can change any module's result.
ALWAYS = ("pyproject.toml", "constraints.txt", "scripts/check_mutants.py")


def configuration(root: Path = ROOT) -> dict:
    """The ``[tool.mutmut]`` table of ``pyproject.toml``."""
    with open(root / "pyproject.toml", "rb") as fh:
        return tomllib.load(fh)["tool"]["mutmut"]


def module_name(path: str) -> str:
    """The dotted module of a source path: ``aquakin/core/lexer.py`` -> ``aquakin.core.lexer``."""
    return path.removesuffix(".py").replace("/", ".")


def selected_modules(changed: list[str], config: dict) -> list[str]:
    """
    The configured modules a change can have altered the result of.

    Parameters
    ----------
    changed : list of str
        The repository-relative paths the branch changed.
    config : dict
        The ``[tool.mutmut]`` table.

    Returns
    -------
    list of str
        Every configured module when a changed path is one of ``ALWAYS`` or a
        test the configuration runs; otherwise the configured modules whose
        source changed. Sorted.
    """
    sources = config["source_paths"]
    tests = config.get("pytest_add_cli_args_test_selection", [])
    if any(path in ALWAYS or path in tests for path in changed):
        return sorted(module_name(p) for p in sources)
    return sorted(module_name(p) for p in sources if p in changed)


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
        row = f"{module}: {total} mutants, {killed} killed, {unkilled} unkilled"
        unchecked = total - killed - unkilled
        rows.append(row + (f", {unchecked} not checked" if unchecked else ""))
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--results", type=Path, help="a saved `mutmut results --all true` output (default: run it)"
    )
    parser.add_argument("--modules", nargs="*", help="check only these dotted modules")
    parser.add_argument(
        "--select", metavar="BASE", help="print the modules to mutate for changes since BASE, and stop"
    )
    args = parser.parse_args(argv)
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
    problems = [
        f"{m} has mutants that were not checked: the run did not finish."
        for m in unfinished(by_module)
    ]
    recorded = RECORDED if args.modules is None else {m: n for m, n in RECORDED.items() if m in args.modules}
    problems += mutant_problems(unkilled_counts(by_module), recorded)
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
