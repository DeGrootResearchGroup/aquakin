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
  (``assert`` statements, ``assert*`` calls, ``pytest.raises`` / ``warns``). An
  ``assert`` of a true constant (``assert True``) is no check, and nothing after
  a ``return`` in the test's own body is counted, since it never runs;
- **a skip or xfail added**: more ``pytest.mark.skip`` / ``xfail`` marks and
  ``pytest.skip`` / ``xfail`` calls than before, however ``pytest``, ``mark``,
  ``skip`` or ``xfail`` was imported (``import pytest as pt``,
  ``from pytest import mark``). ``skipif`` and ``importorskip`` are conditions on
  the environment, which tests.md allows, and are not counted;
- **a tolerance loosened**: a changed line that differs only in its numbers,
  where a tolerance grew (``rtol=``, ``atol=``, ``rel=``, ``abs=``, ``delta=``,
  ``tolerance`` and any name ending in ``tol``; ``decimal=`` /
  ``places=`` shrank; a literal bound right of ``<`` grew or right of ``>``
  shrank in an ``assert``), or that adds a tolerance keyword to an unchanged call.
  The tolerance keywords of each test's calls are also compared through the
  syntax tree, test by test, so a loosened value is found however the lines
  around it moved or what else changed on its line;
- **a ratchet raised**: an entry of a ``RECORDED*`` table that grew or was
  added, or that is written as an expression rather than a number, or a table
  no longer written as a literal. A table the merge base does not have is a new
  ratchet recording today's debt, and is not read;
- **a threshold loosened**: a module-level number the ratchet and limit tests
  compare against (a name starting ``MAX_`` or ending ``_BUDGET``,
  ``_ALLOWANCE`` or ``_LIMIT``, or a tolerance name) that grew, one starting
  ``MIN_`` that shrank, or an entry added to an ``ALLOWED*`` collection;
- **a pytest hook changed**: a ``pytest_*`` function of a ``conftest.py``
  added, removed or rewritten, since a hook can deselect or skip any test.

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

Exits 0 when there is nothing to refuse, 1 on a finding, and 2 when ``--base``
and ``--head`` have no merge base here (``main`` was never fetched). The pre-push
hook runs it too, and skips it on 2.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import json
import re
import subprocess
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
#: Module-level names of a limit a test compares against: larger is looser ...
_CEILING = re.compile(r"^(?:MAX_\w+|\w+_(?:BUDGET|ALLOWANCE|LIMIT))$")
#: ... and smaller is looser.
_FLOOR = re.compile(r"^MIN_\w+$")
#: Module-level collections of permitted exceptions: an added entry is looser.
_ALLOWED = re.compile(r"^ALLOWED\w*$")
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


def _runs(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.stmt]:
    """The statements of a test that run: its body up to its first ``return``."""
    body = []
    for stmt in node.body:
        body.append(stmt)
        if isinstance(stmt, ast.Return):
            break
    return body


def checks_in(node: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    """
    The number of checks in a test: asserts, ``assert*`` calls, raises / warns.

    An ``assert`` of a true constant checks nothing, and the statements after a
    ``return`` in the test's own body never run, so neither is counted.
    """
    count = 0
    for sub in (n for stmt in _runs(node) for n in ast.walk(stmt)):
        if isinstance(sub, ast.Assert):
            count += not (isinstance(sub.test, ast.Constant) and sub.test.value)
        elif isinstance(sub, ast.Call):
            func = sub.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name.lstrip("_").startswith("assert") or name in ("raises", "warns"):
                count += 1
    return count


def _pytest_names(tree: ast.AST) -> tuple[set[str], set[str], set[str]]:
    """
    The names ``tree`` binds to ``pytest``, to ``pytest.mark``, and to
    ``pytest.skip`` / ``xfail``, by any import anywhere in it.

    ``pytest`` itself is always among the first, as the usual spelling.
    """
    modules, marks, calls = {"pytest"}, set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(a.asname or a.name for a in node.names if a.name == "pytest")
        elif isinstance(node, ast.ImportFrom) and node.module == "pytest":
            for alias in node.names:
                bound = alias.asname or alias.name
                if alias.name == "mark":
                    marks.add(bound)
                elif alias.name in _SKIP_CALLS:
                    calls.add(bound)
    return modules, marks, calls


def skips_in(source: str | None) -> list[int]:
    """The line numbers of the skip / xfail marks and calls in ``source``."""
    if source is None:
        return []
    tree = ast.parse(source)
    modules, marks, calls = _pytest_names(tree)
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in _SKIP_MARKS:
            value = node.value
            if (isinstance(value, ast.Attribute) and value.attr == "mark") or (
                isinstance(value, ast.Name) and value.id in marks
            ):
                lines.append(node.lineno)
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute):
                if func.attr in _SKIP_CALLS and getattr(func.value, "id", None) in modules:
                    lines.append(node.lineno)
            elif isinstance(func, ast.Name) and func.id in calls:
                lines.append(node.lineno)
    return sorted(lines)


class Expression(str):
    """A ``RECORDED`` value written as an expression, held as its source text."""


def _number(node: ast.AST) -> float | None:
    """The value of a number literal, signed or not; ``None`` for anything else."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _number(node.operand)
        return None if inner is None else (-inner if isinstance(node.op, ast.USub) else inner)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    return None


def _module_assignments(source: str | None) -> dict[str, ast.AST]:
    """The module-level ``name = value`` (or annotated) assignments of ``source``."""
    found = {}
    for node in ast.parse(source or "").body:
        target = node.targets[0] if isinstance(node, ast.Assign) else getattr(node, "target", None)
        value = getattr(node, "value", None)
        if isinstance(target, ast.Name) and value is not None:
            found[target.id] = value
    return found


def recorded_entries(source: str | None) -> dict[str, dict | None]:
    """
    The module-level ``RECORDED*`` tables of ``source``.

    Returns
    -------
    dict of str to dict or None
        Table name -> {key: (value, line)}; a list, tuple or set table maps
        each element to ``(None, line)``. A value that is not a number literal
        (or a string, ``None`` or boolean constant) is its source text as an
        :class:`Expression`. A table that is not a literal dict, list, tuple or
        set with constant keys, so whose entries cannot be read, is ``None``.
    """
    tables: dict[str, dict | None] = {}
    for name, value in _module_assignments(source).items():
        if not name.startswith("RECORDED"):
            continue
        if isinstance(value, ast.Dict) and all(isinstance(k, ast.Constant) for k in value.keys):
            tables[name] = {
                k.value: (_entry_value(v), k.lineno)
                for k, v in zip(value.keys, value.values, strict=True)
            }
        elif isinstance(value, (ast.List, ast.Tuple, ast.Set)) and all(
            isinstance(e, ast.Constant) for e in value.elts
        ):
            tables[name] = {e.value: (None, e.lineno) for e in value.elts}
        else:
            tables[name] = None
    return tables


def _entry_value(node: ast.AST):
    """A ``RECORDED`` dict value: its number, constant, or :class:`Expression` text."""
    number = _number(node)
    if number is not None:
        return number
    if isinstance(node, ast.Constant):
        return node.value
    return Expression(ast.unparse(node))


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


@dataclass(frozen=True)
class _Match:
    """A test of the merge base and the test of the branch it became (``None``: removed)."""

    name: str
    path: str
    node: ast.AST
    new_path: str | None
    new_node: ast.AST | None


def _matches(old: dict[str, str | None], new: dict[str, str | None]) -> list[_Match]:
    """
    Every test of the merge base, with the branch's test it became.

    A test is matched by name in the same file, else by name in a file that did
    not have it before (moved), else to the most alike new test of its own file
    (renamed).
    """
    old_tests, new_tests = _tests(old), _tests(new)
    arrived = {
        name: (path, node) for (name, path), node in new_tests.items() if (name, path) not in old_tests
    }
    matches = []
    for (name, path), node in sorted(old_tests.items()):
        if (name, path) in new_tests:
            found = (path, new_tests[name, path])
        elif name in arrived:
            found = arrived.pop(name)
        else:
            found = _renamed(node, path, arrived) or (None, None)
        matches.append(_Match(name, path, node, *found))
    return matches


def test_findings(old: dict[str, str | None], new: dict[str, str | None]) -> list[Finding]:
    """The removed tests and the tests with fewer checks, over all changed files."""
    findings = []
    for m in _matches(old, new):
        if m.new_node is None or m.new_path is None:
            findings.append(Finding(m.path, m.node.lineno, f"removes the test {m.name}"))
            continue
        before, after = checks_in(m.node), checks_in(m.new_node)
        if after < before:
            findings.append(
                Finding(m.new_path, m.new_node.lineno, f"{m.name} has {after} checks, {before} before")
            )
    return findings


def _tolerance_keywords(node: ast.AST, source: str) -> dict[str, list[tuple[float, str, int, str]]]:
    """
    The literal tolerance keywords of the calls in a test, in source order.

    Returns
    -------
    dict of str to list
        Keyword -> ``(value, its text, its line, the call with every tolerance
        value masked)`` per use.
    """
    found: dict[str, list] = {}
    calls = sorted(
        (n for n in ast.walk(node) if isinstance(n, ast.Call)), key=lambda n: (n.lineno, n.col_offset)
    )
    for call in calls:
        masked = _masked(call)
        for kw in call.keywords:
            value = _number(kw.value)
            if kw.arg is None or value is None or not _is_tolerance(kw.arg):
                continue
            text = ast.get_source_segment(source, kw.value) or ast.unparse(kw.value)
            found.setdefault(kw.arg, []).append((value, text, kw.value.lineno, masked))
    return found


def _is_tolerance(name: str) -> bool:
    return bool(_TOLERANCE.match(name)) or name.lower() in _DIGITS


def _masked(call: ast.Call) -> str:
    """A call's source with the values of its tolerance keywords replaced by ``#``."""
    keywords = [
        ast.keyword(kw.arg, ast.Name("#")) if kw.arg and _is_tolerance(kw.arg) else kw
        for kw in call.keywords
    ]
    return ast.unparse(ast.Call(call.func, call.args, keywords))


def _paired(was: list, now: list) -> list[tuple]:
    """Pair one keyword's uses before and after: in order when there are as many,
    else by the call they are in, masked."""
    if len(was) == len(now):
        return list(zip(was, now, strict=True))
    by_call = {use[3]: use for use in was}
    return [(by_call[use[3]], use) for use in now if use[3] in by_call]


def ast_tolerance_findings(old: dict[str, str | None], new: dict[str, str | None]) -> list[Finding]:
    """
    The tolerance keywords loosened in a test, compared test by test through the
    syntax tree, so whatever else changed on or around the line does not hide it.
    """
    findings = []
    for m in _matches(old, new):
        if m.new_node is None or m.new_path is None:
            continue
        before = _tolerance_keywords(m.node, old[m.path] or "")
        after = _tolerance_keywords(m.new_node, new[m.new_path] or "")
        for name in sorted(set(before) & set(after)):
            for (a, a_text, _, _), (b, b_text, line, _) in _paired(before[name], after[name]):
                if _looser(name, a, b):
                    why = f"{name} loosened from {a_text} to {b_text}"
                    findings.append(Finding(m.new_path, line, why))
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


#: A ``RECORDED*`` table named with this prefix is a floor, which may only rise
#: (``RECORDED_FLOOR_COVERAGE``: reactions checked in full); every other
#: ``RECORDED*`` table is a ceiling of recorded debt, which may only fall.
FLOOR_PREFIX = "RECORDED_FLOOR"


def is_floor(table: str) -> bool:
    """Whether the ``RECORDED*`` table ``table`` is a floor (may only rise)."""
    return table.startswith(FLOOR_PREFIX)


def _kind(table: str) -> str:
    return "floor" if is_floor(table) else "ceiling"


def ratchet_findings(old: dict[str, str | None], new: dict[str, str | None]) -> list[Finding]:
    """
    The ``RECORDED*`` changes that weaken a ratchet: a ceiling entry raised or
    added, a floor entry lowered or removed, an entry or table rewritten as an
    expression, a floor table removed, and a table replaced by one of the
    other direction (:func:`_direction_findings`).
    """
    findings = []
    for path in sorted(set(old) | set(new)):
        before = recorded_entries(old.get(path))
        after = recorded_entries(new.get(path))
        lines = _assignment_lines(new.get(path))
        for table, entries in after.items():
            if table not in before:
                continue
            if entries is None:
                if before[table] is not None:
                    why = f"writes {table} as an expression, so its entries cannot be compared"
                    findings.append(Finding(path, lines[table], why))
                continue
            findings += _entry_findings(path, table, entries, before[table] or {})
        old_lines = _assignment_lines(old.get(path))
        findings += [
            Finding(path, old_lines[table], f"removes the floor table {table}")
            for table in sorted(before.keys() - after.keys())
            if is_floor(table)
        ]
    return findings + _direction_findings(old, new)


def _direction_findings(old: dict[str, str | None], new: dict[str, str | None]) -> list[Finding]:
    """
    Each ``RECORDED*`` table added where one of the other direction was
    removed, in any changed file: a ceiling renamed to a floor (or the
    reverse) turns the entries' growth from debt into progress, so the
    switch itself waits for approval. The names need not match, and the two
    may be in different files (a table moved); a new table with none removed
    passes.
    """
    removed, added = [], []
    for path in sorted(set(old) | set(new)):
        before = set(recorded_entries(old.get(path)))
        after = set(recorded_entries(new.get(path)))
        removed += [(path, t) for t in sorted(before - after)]
        added += [(path, t) for t in sorted(after - before)]
    findings = []
    for path, table in added:
        gone = [f"{t} ({p})" for p, t in removed if is_floor(t) != is_floor(table)]
        if gone:
            other = "ceiling" if is_floor(table) else "floor"
            why = (
                f"adds the {_kind(table)} table {table} where the {other} table "
                f"{', '.join(gone)} was removed, so its entries change direction"
            )
            findings.append(Finding(path, _assignment_lines(new.get(path))[table], why))
    return findings


def _assignment_lines(source: str | None) -> dict[str, int]:
    """Name -> the line of its module-level assignment in ``source``."""
    return {name: value.lineno for name, value in _module_assignments(source).items()}


def _entry_findings(path: str, table: str, entries: dict, before: dict) -> list[Finding]:
    """The entries of one ``RECORDED*`` table that weaken it: of a ceiling, one
    raised or added; of a floor, one lowered or removed; of either, one
    rewritten as an expression."""
    floor = is_floor(table)
    findings = []
    for key, (value, line) in entries.items():
        prior = before.get(key)
        if prior is None:
            if not floor:
                findings.append(Finding(path, line, f"adds {key!r} to {table}"))
        elif isinstance(value, Expression):
            if value != prior[0]:
                why = f"writes {table}[{key!r}] as the expression {value}"
                findings.append(Finding(path, line, why))
        elif isinstance(value, (int, float)) and isinstance(prior[0], (int, float)):
            if not floor and value > prior[0]:
                why = f"raises {table}[{key!r}] from {prior[0]} to {value}"
                findings.append(Finding(path, line, why))
            elif floor and value < prior[0]:
                why = f"lowers the floor {table}[{key!r}] from {prior[0]} to {value}"
                findings.append(Finding(path, line, why))
    if floor:
        findings += [
            Finding(path, before[key][1], f"removes {key!r} from the floor table {table}")
            for key in before
            if key not in entries
        ]
    return findings


def _threshold_direction(name: str) -> int:
    """+1 when a larger value of the module-level number ``name`` is looser, -1
    when a smaller one is, 0 when it is no threshold."""
    if _CEILING.match(name) or _TOLERANCE.match(name):
        return 1
    if _FLOOR.match(name) or name.lower() in _DIGITS:
        return -1
    return 0


def _elements(node: ast.AST) -> list[str] | None:
    """The entries of a literal collection (a dict's keys) as source text."""
    if isinstance(node, ast.Dict):
        pairs = zip(node.keys, node.values, strict=True)
        return [ast.unparse(k) if k is not None else "**" + ast.unparse(v) for k, v in pairs]
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return [ast.unparse(e) for e in node.elts]
    return None


def threshold_findings(old: dict[str, str | None], new: dict[str, str | None]) -> list[Finding]:
    """
    The module-level thresholds the branch loosens.

    A number whose name says it is a limit (``MAX_*``, ``*_BUDGET``,
    ``*_ALLOWANCE``, ``*_LIMIT`` or a tolerance name: larger is looser;
    ``MIN_*``, ``decimal`` / ``places``: smaller is looser) that moved the loose
    way, and an entry added to an ``ALLOWED*`` collection. A name the merge
    base does not have is new, and is not read.
    """
    findings = []
    for path, src in sorted(new.items()):
        before = _module_assignments(old.get(path))
        for name, value in _module_assignments(src).items():
            if name not in before:
                continue
            was, now = _number(before[name]), _number(value)
            direction = _threshold_direction(name)
            if direction and was is not None and now is not None and (now - was) * direction > 0:
                old_text, new_text = ast.unparse(before[name]), ast.unparse(value)
                why = f"{name} loosened from {old_text} to {new_text}"
                findings.append(Finding(path, value.lineno, why))
            elif direction and was is not None and now is None:
                findings.append(
                    Finding(path, value.lineno, f"writes {name} as the expression {ast.unparse(value)}")
                )
            elif _ALLOWED.match(name) and (kept := _elements(before[name])) is not None:
                added = [e for e in (_elements(value) or ["<an expression>"]) if e not in kept]
                findings += [Finding(path, value.lineno, f"adds {e} to {name}") for e in added]
    return findings


def _hooks(source: str | None) -> dict[str, ast.AST]:
    """The module-level ``pytest_*`` hook functions of a ``conftest.py``."""
    try:
        body = ast.parse(source or "").body
    except SyntaxError:
        return {}
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    return {n.name: n for n in body if isinstance(n, functions) and n.name.startswith("pytest_")}


def hook_findings(old: dict[str, str | None], new: dict[str, str | None]) -> list[Finding]:
    """The ``pytest_*`` hooks of the changed ``conftest.py`` files added, removed or rewritten."""
    findings = []
    for path in sorted(set(old) | set(new)):
        if path.rsplit("/", 1)[-1] != "conftest.py":
            continue
        before, after = _hooks(old.get(path)), _hooks(new.get(path))
        for name in sorted(set(before) | set(after)):
            if name not in after:
                findings.append(Finding(path, before[name].lineno, f"removes the pytest hook {name}"))
            elif name not in before:
                findings.append(Finding(path, after[name].lineno, f"adds the pytest hook {name}"))
            elif ast.dump(before[name]) != ast.dump(after[name]):
                findings.append(Finding(path, after[name].lineno, f"changes the pytest hook {name}"))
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
    findings = (
        test_findings(tests_old, tests_new)
        + skip_findings(tests_old, tests_new)
        + tolerance_findings(diff)
        + ast_tolerance_findings(tests_old, tests_new)
        + ratchet_findings(old, new)
        + threshold_findings(old, new)
        + hook_findings(old, new)
    )
    # The line and syntax-tree comparisons can find the same loosening once each.
    return list(dict.fromkeys(findings))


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
    try:
        merge_base(args.base, args.head)
    except subprocess.CalledProcessError:
        print(f"Cannot compare the tests: {args.head} has no merge base with {args.base} here (run `git fetch`).")
        return 2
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
