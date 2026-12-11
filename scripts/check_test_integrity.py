"""Refuse a branch that weakens a test, unless the owner has approved it.

``CLAUDE.md`` says "Never change a test to make it pass (loosen a tolerance,
delete an assertion, add a skip or ``xfail``) unless the test itself was
wrong", and the ratchet tests say "Never raise" a recorded debt. Those rules
used to rely on someone reading the diff. This script reads it instead: it
compares every test file the branch changed (``tests/**``, plus the root
``conftest.py`` and the scripts whose ``RECORDED`` tables are ratchets) with its
version at the merge base and reports

- **a test removed**: a test function that exists at the merge base and in no
  changed file of the branch. A test moved to another file is not removed, nor
  is one renamed: a test that vanished is matched to a new test of the same
  file whose body is at least ``RENAMED_SIMILARITY`` alike, and compared to it;
- **an assertion removed**: a test that keeps its name but has fewer checks
  (``assert`` statements, ``assert*`` calls, ``pytest.raises`` / ``warns``);
- **a skip or xfail added**: more ``pytest.mark.skip`` / ``xfail`` marks and
  ``pytest.skip`` / ``xfail`` calls than before. ``skipif`` and
  ``importorskip`` are conditions on the environment, which tests.md allows,
  and are not counted;
- **a tolerance loosened**: a changed line that differs only in its numbers,
  where a tolerance grew (``rtol=``, ``atol=``, ``rel=``, ``abs=``, ``delta=``,
  ``tolerance`` and any name ending in ``tol``; ``decimal=`` /
  ``places=`` shrank; a literal bound right of ``<`` grew or right of ``>``
  shrank in an ``assert``), or that adds a tolerance keyword to an unchanged call;
- **a ratchet raised**: an entry of a ``RECORDED*`` table that grew or was
  added. A table the merge base does not have is a new ratchet recording
  today's debt, and is not read.

The CI job ``test integrity`` runs it on every pull request. A finding is not
always wrong (a test that was itself wrong, a tolerance a new method justifies):
the owner then applies the ``test-weakening-approved`` label, and the job reruns
with ``--report-only``, which lists the findings and passes.

It also reports, as a separate group with its own label, **a recorded number
changed**: a value of a ``tests/golden/*.json`` record that differs from the
merge base's, a record deleted, or a change to the settings in
``tests/golden_numbers.py`` that decide what is recorded and how closely it must
match (``GOVERNING``). Those records are the numbers the shipped models and
benchmark plants give, and changing them is the owner's decision
(``CLAUDE.md``, *Decisions that are the owner's*); a new record is not a
change. The owner approves with ``numbers-changed-approved``
(``--numbers-approved``), which does not approve a weakened test, nor the other
way round.

Usage::

    python scripts/check_test_integrity.py [--base origin/main] [--report-only] [--numbers-approved]
"""

from __future__ import annotations

import argparse
import ast
import difflib
import json
import re
import sys
from dataclasses import dataclass

from _test_changes import (
    changed_files,
    default_base,
    git,
    is_test_file,
    merge_base,
    source_at,
    test_functions,
)

#: Paths outside ``tests/`` whose changes are read: the root pytest
#: configuration and the scripts whose ``RECORDED`` tables are ratchets.
EXTRA_PATHS = (
    "conftest.py",
    "scripts/check_fast_tier_budget.py",
    "scripts/check_mutants.py",
)
NUMBER = r"[-+]?(?:\d[\d_]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_NUMBER = re.compile(NUMBER)
_NAMED = re.compile(rf"\b(\w+)\s*=\s*({NUMBER})")
_BOUND = re.compile(rf"(<=?|>=?)\s*({NUMBER})\b")
_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
#: Keywords and names that hold a tolerance: larger is looser ...
_TOLERANCE = re.compile(r"(?i)^(?:\w*tol|rel|abs|delta|tolerance)$")
#: ... except these, where smaller is looser.
_DIGITS = {"decimal", "places"}
_TOLERANCE_KWARG = re.compile(r",\s*(?:rtol|atol|rel|abs)\s*=\s*[^,()]+")
_SKIP_MARKS = {"skip", "xfail"}
_SKIP_CALLS = {"skip", "xfail"}
#: The recorded numbers, and the module whose ``GOVERNING`` settings decide them.
GOLDEN = "tests/golden/"
GOLDEN_MODULE = "tests/golden_numbers.py"
#: The settings of ``GOLDEN_MODULE`` whose change changes what is recorded or
#: how closely a recomputed number must match.
GOVERNING = ("BATCH_T", "BATCH_RTOL", "BATCH_ATOL", "TOLERANCE", "FLOOR")
#: How many changed names a finding lists before it says "and N more".
LISTED = 5
#: How alike (difflib ratio of the unparsed bodies) a new test must be to a
#: vanished one of the same file to count as that test renamed.
RENAMED_SIMILARITY = 0.6


@dataclass(frozen=True)
class Finding:
    """One way the branch weakens a test."""

    path: str
    line: int
    message: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.message}"


def checks_in(node: ast.AST) -> int:
    """The number of checks in a test: asserts, ``assert*`` calls, raises / warns."""
    count = 0
    for sub in ast.walk(node):
        if isinstance(sub, ast.Assert):
            count += 1
        elif isinstance(sub, ast.Call):
            func = sub.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name.lstrip("_").startswith("assert") or name in ("raises", "warns"):
                count += 1
    return count


def skips_in(source: str | None) -> list[int]:
    """The line numbers of the skip / xfail marks and calls in ``source``."""
    if source is None:
        return []
    lines = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and node.attr in _SKIP_MARKS:
            value = node.value
            if isinstance(value, ast.Attribute) and value.attr == "mark":
                lines.append(node.lineno)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            func = node.func
            if func.attr in _SKIP_CALLS and getattr(func.value, "id", None) == "pytest":
                lines.append(node.lineno)
    return sorted(lines)


def recorded_entries(source: str | None) -> dict[str, dict]:
    """
    The module-level ``RECORDED*`` tables of ``source``.

    Returns
    -------
    dict of str to dict
        Table name -> {key: (value, line)}; a list, tuple or set table maps
        each element to ``(None, line)``.
    """
    if source is None:
        return {}
    tables = {}
    for node in ast.parse(source).body:
        target = node.targets[0] if isinstance(node, ast.Assign) else getattr(node, "target", None)
        name = getattr(target, "id", "")
        value = getattr(node, "value", None)
        if not name.startswith("RECORDED") or value is None:
            continue
        if isinstance(value, ast.Dict):
            tables[name] = {
                ast.literal_eval(k): (ast.literal_eval(v), k.lineno)
                for k, v in zip(value.keys, value.values, strict=True)
                if isinstance(k, ast.Constant) and isinstance(v, ast.Constant)
            }
        elif isinstance(value, (ast.List, ast.Tuple, ast.Set)):
            tables[name] = {
                e.value: (None, e.lineno) for e in value.elts if isinstance(e, ast.Constant)
            }
    return tables


def _looser(name: str, old: float, new: float) -> bool:
    """Whether changing the tolerance ``name`` from ``old`` to ``new`` loosens it."""
    if name.lower() in _DIGITS:
        return new < old
    return bool(_TOLERANCE.match(name)) and new > old


def _bound_looser(op: str, old: float, new: float) -> bool:
    return new > old if op.startswith("<") else new < old


def loosened(old_line: str, new_line: str) -> str | None:
    """
    How ``new_line`` loosens a tolerance of ``old_line``, or ``None``.

    The two must be the same line but for their numbers, or ``new_line`` must
    be ``old_line`` with a tolerance keyword (``rtol=``, ``atol=``, ``rel=``,
    ``abs=``) added to a call.
    """
    if _NUMBER.sub("#", old_line) == _NUMBER.sub("#", new_line):
        for (name, a), (_, b) in zip(_NAMED.findall(old_line), _NAMED.findall(new_line), strict=False):
            if _looser(name, float(a), float(b)):
                return f"{name} loosened from {a} to {b}"
        if new_line.lstrip().startswith("assert"):
            for (op, a), (_, b) in zip(_BOUND.findall(old_line), _BOUND.findall(new_line), strict=False):
                if _bound_looser(op, float(a), float(b)):
                    return f"the bound '{op} {a}' loosened to '{op} {b}'"
        return None
    added = _TOLERANCE_KWARG.findall(new_line)
    if added and _TOLERANCE_KWARG.sub("", new_line) == old_line and not _TOLERANCE_KWARG.search(old_line):
        return f"adds a tolerance ({added[0].lstrip(', ')}) to an unchanged check"
    return None


def _hunks(diff: str):
    """Yield ``(path, removed lines, added lines, first added line number)`` per hunk."""
    path, removed, added, start, header = None, [], [], 0, False
    for row in [*diff.splitlines(), "diff --git end"]:
        hunk = _HUNK.match(row)
        if hunk or row.startswith("diff --git "):
            if path and (removed or added):
                yield path, removed, added, start
            removed, added = [], []
            header = not hunk
            start = int(hunk.group(1)) if hunk else 0
        elif header:
            if row.startswith("+++ "):
                path = row[6:] if row.startswith("+++ b/") else None
        elif row.startswith("-"):
            removed.append(row[1:])
        elif row.startswith("+"):
            added.append(row[1:])


def tolerance_findings(diff: str) -> list[Finding]:
    """The loosened tolerances of a ``git diff -U0``, pairing each hunk's lines in order."""
    findings = []
    for path, removed, added, start in _hunks(diff):
        if len(removed) != len(added):
            continue
        for offset, (old, new) in enumerate(zip(removed, added, strict=True)):
            why = loosened(old, new)
            if why:
                findings.append(Finding(path, start + offset, why))
    return findings


def _tests(sources: dict[str, str | None]) -> dict[tuple[str, str], ast.AST]:
    """``(test name, path)`` -> node, over every file of ``sources``."""
    return {
        (name, path): node for path, src in sources.items() for name, node in test_functions(src).items()
    }


def _body(node: ast.AST) -> str:
    """A test's body as source, without its docstring."""
    body = node.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    return "\n".join(ast.unparse(stmt) for stmt in body)


def _renamed(node: ast.AST, path: str, arrived: dict) -> tuple[str, ast.AST] | None:
    """The new test of ``path`` most like ``node``, if alike enough to be it renamed."""
    best, best_ratio = None, RENAMED_SIMILARITY
    for name, (new_path, new_node) in sorted(arrived.items()):
        if new_path != path:
            continue
        ratio = difflib.SequenceMatcher(None, _body(node), _body(new_node)).ratio()
        if ratio >= best_ratio:
            best, best_ratio = name, ratio
    return None if best is None else arrived.pop(best)


def test_findings(old: dict[str, str | None], new: dict[str, str | None]) -> list[Finding]:
    """
    The removed tests and the tests with fewer checks, over all changed files.

    A test is matched by name in the same file, else by name in a file that did
    not have it before (moved), else to the most alike new test of its own file
    (renamed).
    """
    old_tests, new_tests = _tests(old), _tests(new)
    arrived = {
        name: (path, node) for (name, path), node in new_tests.items() if (name, path) not in old_tests
    }
    findings = []
    for (name, path), node in sorted(old_tests.items()):
        if (name, path) in new_tests:
            new_path, new_node = path, new_tests[name, path]
        elif name in arrived:
            new_path, new_node = arrived.pop(name)
        elif (match := _renamed(node, path, arrived)) is not None:
            new_path, new_node = match
        else:
            findings.append(Finding(path, node.lineno, f"removes the test {name}"))
            continue
        before, after = checks_in(node), checks_in(new_node)
        if after < before:
            findings.append(
                Finding(new_path, new_node.lineno, f"{name} has {after} checks, {before} before")
            )
    return findings


def skip_findings(old: dict[str, str | None], new: dict[str, str | None]) -> list[Finding]:
    """
    The skips and xfails added, when the changed files have more than before.

    Each is reported at a line whose text no skip of the merge base had.
    """
    def texts(sources):
        return {
            (path, src.splitlines()[line - 1].strip()): line
            for path, src in sources.items()
            for line in skips_in(src)
        }

    before, after = texts(old), texts(new)
    if sum(len(skips_in(s)) for s in new.values()) <= sum(len(skips_in(s)) for s in old.values()):
        return []
    old_lines = {text for _, text in before}
    return [
        Finding(path, line, "adds a skip or xfail")
        for (path, text), line in sorted(after.items())
        if text not in old_lines
    ]


def ratchet_findings(old: dict[str, str | None], new: dict[str, str | None]) -> list[Finding]:
    """The ``RECORDED*`` entries that grew or were added."""
    findings = []
    for path, src in sorted(new.items()):
        before = recorded_entries(old.get(path))
        for table, entries in recorded_entries(src).items():
            for key, (value, line) in entries.items():
                if table not in before:
                    continue
                prior = before[table].get(key)
                if prior is None:
                    findings.append(Finding(path, line, f"adds {key!r} to {table}"))
                elif value is not None and prior[0] is not None and value > prior[0]:
                    findings.append(
                        Finding(path, line, f"raises {table}[{key!r}] from {prior[0]} to {value}")
                    )
    return findings


def _flatten(tree, prefix: str = "") -> dict[str, object]:
    """``{"a": {"b": 1.0}}`` -> ``{"a.b": 1.0}``."""
    if not isinstance(tree, dict):
        return {prefix: tree}
    flat = {}
    for key, value in tree.items():
        flat.update(_flatten(value, f"{prefix}.{key}" if prefix else str(key)))
    return flat


def _settings(source: str | None) -> dict[str, str]:
    """The ``GOVERNING`` module-level assignments of ``source``, as unparsed text."""
    found = {}
    for node in ast.parse(source or "").body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in GOVERNING:
                found[target.id] = ast.unparse(node.value)
    return found


def number_findings(old: dict[str, str | None], new: dict[str, str | None]) -> list[Finding]:
    """
    The recorded numbers the branch changes.

    Parameters
    ----------
    old, new : dict of str to str or None
        Path -> its text at the merge base and at the head (``None`` where the
        file does not exist), for the changed ``tests/golden/*.json`` records
        and ``tests/golden_numbers.py``.

    Returns
    -------
    list of Finding
        One per record whose values changed or that was deleted, naming the
        first ``LISTED`` changed values, and one per changed ``GOVERNING``
        setting. A record, or the module, added is not a finding.
    """
    findings = []
    for path in sorted(old):
        if old[path] is None:
            continue
        if path == GOLDEN_MODULE:
            before, after = _settings(old[path]), _settings(new.get(path))
            findings += [
                Finding(path, 1, f"changes {name} from {before.get(name)} to {after.get(name)}")
                for name in GOVERNING
                if before.get(name) != after.get(name)
            ]
            continue
        if new.get(path) is None:
            findings.append(Finding(path, 1, "deletes the record"))
            continue
        was, now = _flatten(json.loads(old[path])), _flatten(json.loads(new[path]))
        moved = sorted(k for k in set(was) | set(now) if was.get(k) != now.get(k))
        if moved:
            more = f" and {len(moved) - LISTED} more" if len(moved) > LISTED else ""
            names = ", ".join(moved[:LISTED])
            findings.append(Finding(path, 1, f"changes {len(moved)} recorded numbers: {names}{more}"))
    return findings


def _is_numbers_file(path: str) -> bool:
    return path == GOLDEN_MODULE or (path.startswith(GOLDEN) and path.endswith(".json"))


def golden_findings(base: str, head: str = "HEAD") -> list[Finding]:
    """Every recorded number the commits from the merge base of ``base`` to ``head`` change."""
    base_sha = merge_base(base, head)
    changed = [path for path in changed_files(base_sha, head) if _is_numbers_file(path)]
    old = {path: source_at(base_sha, path) for path in changed}
    new = {path: source_at(head, path) for path in changed}
    return number_findings(old, new)


def integrity_findings(base: str, head: str = "HEAD") -> list[Finding]:
    """Every way the commits from the merge base of ``base`` to ``head`` weaken a test."""
    base_sha = merge_base(base, head)
    changed = [
        path
        for path in changed_files(base_sha, head)
        if path in EXTRA_PATHS or (path.startswith("tests/") and path.endswith(".py"))
    ]
    old = {path: source_at(base_sha, path) for path in changed}
    new = {path: source_at(head, path) for path in changed}
    tests_old = {p: s for p, s in old.items() if is_test_file(p)}
    tests_new = {p: s for p, s in new.items() if is_test_file(p)}
    diff = git("diff", "-U0", "--no-renames", base_sha, head, "--", *changed) if changed else ""
    return (
        test_findings(tests_old, tests_new)
        + skip_findings(tests_old, tests_new)
        + tolerance_findings(diff)
        + ratchet_findings(old, new)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--base", help="branch compared with (default: main of the upstream repository's remote)"
    )
    parser.add_argument("--head", default="HEAD", help="commit checked")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="list the weakened tests but pass on them (test-weakening-approved)",
    )
    parser.add_argument(
        "--numbers-approved",
        action="store_true",
        help="list the changed recorded numbers but pass on them (numbers-changed-approved)",
    )
    args = parser.parse_args(argv)
    args.base = args.base or default_base()
    weakened = _report_weakened(integrity_findings(args.base, args.head), args.report_only)
    numbers = _report_numbers(golden_findings(args.base, args.head), args.numbers_approved)
    return 1 if weakened or numbers else 0


def _report_weakened(findings: list[Finding], approved: bool) -> bool:
    """Print the weakened tests; whether they fail the check."""
    for finding in findings:
        print(finding)
    if not findings:
        print("No test was weakened.")
        return False
    if approved:
        print(f"{len(findings)} finding(s), approved with the test-weakening-approved label.")
        return False
    print(
        f"\n{len(findings)} finding(s). Do not weaken a test to make it pass (CLAUDE.md, "
        "'No shortcuts'). If the test itself was wrong, say why in the PR and ask the "
        "owner to apply the test-weakening-approved label."
    )
    return True


def _report_numbers(findings: list[Finding], approved: bool) -> bool:
    """Print the changed recorded numbers, if any; whether they fail the check."""
    if not findings:
        return False
    print()
    for finding in findings:
        print(finding)
    if approved:
        print(f"{len(findings)} recorded-number change(s), approved with the numbers-changed-approved label.")
        return False
    print(
        f"\n{len(findings)} recorded-number change(s). A change that makes a shipped model or "
        "benchmark give different numbers is the owner's decision (CLAUDE.md). Say in the PR "
        "what moved and why, and ask the owner to apply the numbers-changed-approved label."
    )
    return True


if __name__ == "__main__":
    sys.exit(main())
