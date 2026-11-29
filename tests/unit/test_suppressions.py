"""Suppressions carry a reason, and a broad ``except`` does not swallow errors.

``CLAUDE.md``'s Engineering Standards say: "No suppressions without a reason on
the line: ``# noqa``, a new ruff ``ignore``, ``# pragma: no cover``,
``warnings.simplefilter("ignore")``", and "Catch the specific exception you
expect and let the rest propagate". Both used to depend on a reviewer reading
the diff. This module checks them over every Python file of the repository
(the packages, ``tests/``, ``scripts/``, ``examples/``, ``docs/`` and the root
files):

- a ``# noqa: CODE``, ``# type: ignore[...]``, ``# pyright: ignore[...]``,
  ``# pragma: no cover`` or ``# pragma: no mutate`` (mutmut's, see
  ``scripts/check_mutants.py``) comment has text after its codes, saying why. A bare
  ``# noqa`` (no code) is refused outright, as ruff's ``PGH004`` also does.
  ``if TYPE_CHECKING:  # pragma: no cover`` needs no more: the condition is the
  reason. Unused ``noqa`` codes are ruff's ``RUF100``.
- a ``warnings.simplefilter("ignore", ...)`` or ``filterwarnings("ignore", ...)``
  call has a comment on its line or on the line directly above it (a
  ``with warnings.catch_warnings():`` line in between is skipped).
- an ``except`` that catches ``Exception``, ``BaseException`` or everything
  (a bare ``except:``) and raises nothing from its body is counted per file,
  as a ratchet like ``test_raises_match.py``: the recorded debt may only
  shrink. A handler that raises (re-raises, or raises a clearer error ``from``
  the caught one) does not hide the failure and is not counted.

Comments are read with :mod:`tokenize`, so a string that contains ``# noqa``
(as the samples below do) is not a comment. Everything here is text and AST
processing: no JAX, no ``aquakin`` import.
"""

import ast
import io
import re
import tokenize
from pathlib import Path

from tests.ratchet import ratchet_problems

ROOT = Path(__file__).parents[2]
FOLDERS = ("aquakin", "aquakin_ui", "scripts", "tests", "examples", "docs")
ROOT_FILES = ("conftest.py", "setup.py")
BROAD = {"Exception", "BaseException"}

# Pre-existing debt: file -> number of broad handlers that raise nothing.
# Lower an entry when you fix some; delete it at 0. Never raise one: catch the
# exception you expect instead.
RECORDED = {
    "aquakin/__main__.py": 2,
    "aquakin/integrate/calibration/multistart.py": 2,
    "aquakin/integrate/calibration/result.py": 1,
    "aquakin/integrate/calibration/sampling.py": 1,
    "aquakin/integrate/profile.py": 1,
    "aquakin/plant/catalog.py": 1,
    "aquakin/plant/plant.py": 1,
    "aquakin/plant/spec.py": 1,
    "aquakin/plant/steady_solve.py": 1,
    "aquakin/study/form.py": 2,
    "aquakin/study/study.py": 1,
    "aquakin_ui/app.py": 2,
    "aquakin_ui/files.py": 1,
    "docs/conf.py": 1,
    "scripts/verify_sumo_asm.py": 1,
    "tests/mem_watchdog.py": 1,
    "tests/ui/inprocess.py": 1,
}

# A suppression comment, and what must follow it. The codes are a
# comma-separated list (noqa) or one bracketed list (type / pyright ignore).
NOQA = re.compile(r"#\s*noqa\b(?P<codes>:\s*[A-Z]+[0-9]+(?:\s*,\s*[A-Z]+[0-9]+)*)?(?P<rest>.*)")
IGNORE = re.compile(r"#\s*(?:type|pyright):\s*ignore(?:\[[^\]]*\])?(?P<rest>.*)")
PRAGMA = re.compile(r"#\s*pragma:\s*no\s+cover(?P<rest>.*)")
NO_MUTATE = re.compile(r"#\s*pragma:\s*no\s+mutate(?P<rest>.*)")
TYPE_CHECKING_LINE = re.compile(r"^\s*(?:el)?if\s+(?:typing\.)?TYPE_CHECKING\s*:")
# Text that says something: at least one letter after the separators.
REASON = re.compile(r"[A-Za-z]")


def python_files(root=ROOT):
    """Every checked Python file, in a stable order."""
    files = [root / name for name in ROOT_FILES]
    for folder in FOLDERS:
        files += sorted((root / folder).rglob("*.py"))
    return [f for f in files if f.is_file() and "_build" not in f.parts]


def _comments(source):
    """``(line number, comment text)`` for every comment token of ``source``."""
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return [(tok.start[0], tok.string) for tok in tokens if tok.type == tokenize.COMMENT]


def unexplained_suppressions(source):
    """
    The suppression comments in ``source`` that give no reason.

    Returns
    -------
    list of tuple of (int, str)
        ``(line number, what is missing)`` in line order.
    """
    lines = source.splitlines()
    problems = []
    for lineno, comment in _comments(source):
        noqa = NOQA.search(comment)
        if noqa and not noqa.group("codes"):
            problems.append((lineno, "a blanket # noqa: name the rule and why"))
            continue
        for kind, match in (
            ("# noqa", noqa),
            ("# type/pyright: ignore", IGNORE.search(comment)),
            ("# pragma: no cover", PRAGMA.search(comment)),
            ("# pragma: no mutate", NO_MUTATE.search(comment)),
        ):
            if match is None or REASON.search(match.group("rest")):
                continue
            if kind == "# pragma: no cover" and TYPE_CHECKING_LINE.match(lines[lineno - 1]):
                continue
            problems.append((lineno, f"{kind} without a reason after it"))
    return problems


def _is_ignore_filter(node):
    """Whether ``node`` is a ``simplefilter`` / ``filterwarnings`` "ignore" call."""
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
    if name not in ("simplefilter", "filterwarnings") or not node.args:
        return False
    action = node.args[0]
    return isinstance(action, ast.Constant) and action.value == "ignore"


def unexplained_warning_filters(source):
    """The line numbers of "ignore" warning filters with no comment beside them."""
    lines = source.splitlines()
    commented = {lineno for lineno, _ in _comments(source)}
    found = []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and _is_ignore_filter(node)):
            continue
        above = node.lineno - 1
        if above >= 1 and "catch_warnings(" in lines[above - 1]:
            above -= 1
        whole_line_comment = above >= 1 and lines[above - 1].lstrip().startswith("#")
        if node.lineno not in commented and not whole_line_comment:
            found.append(node.lineno)
    return sorted(found)


def _swallows(handler):
    """Whether ``handler`` catches everything (or ``Exception``) and raises nothing."""
    if handler.type is not None:
        caught = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
        if not any(isinstance(n, ast.Name) and n.id in BROAD for n in caught):
            return False
    return not any(isinstance(stmt, ast.Raise) for stmt in handler.body)


def broad_excepts(source):
    """The line numbers of the broad ``except`` handlers in ``source`` that raise nothing."""
    tree = ast.parse(source)
    return sorted(n.lineno for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler) and _swallows(n))


def broad_except_counts(root=ROOT):
    """File (repository-relative) -> number of swallowing broad handlers, nonzero only."""
    counts = {}
    for file in python_files(root):
        n = len(broad_excepts(file.read_text()))
        if n:
            counts[file.relative_to(root).as_posix()] = n
    return counts


def _too_many(path, now, allowed):
    return (
        f"{path} has {now} except clauses that catch Exception (or everything) and "
        f"raise nothing, {now - allowed} more than its recorded {allowed}. Catch "
        "the specific exception you expect and let the rest propagate (CLAUDE.md, "
        "'No shortcuts')."
    )


def broad_except_problems(counts, recorded):
    """Messages for files over their recorded count, or with a stale entry."""
    return ratchet_problems(
        counts, recorded, table=f"RECORDED in {Path(__file__).name}", too_many=_too_many
    )


# --- the checks on this repository --------------------------------------------


def test_every_suppression_gives_its_reason():
    problems = [
        f"{file.relative_to(ROOT)}:{lineno}: {what}"
        for file in python_files()
        for lineno, what in unexplained_suppressions(file.read_text())
    ]
    assert not problems, "\n".join(problems)


def test_every_ignored_warning_gives_its_reason():
    problems = [
        f"{file.relative_to(ROOT)}:{lineno}: a warning filter set to 'ignore' with no "
        "comment on its line or the line above saying why the warning is expected"
        for file in python_files()
        for lineno in unexplained_warning_filters(file.read_text())
    ]
    assert not problems, "\n".join(problems)


def test_broad_excepts_do_not_grow():
    problems = broad_except_problems(broad_except_counts(), RECORDED)
    assert not problems, "\n".join(problems)


# --- the checks themselves ----------------------------------------------------

SUPPRESSIONS = '''
import x  # noqa: F401 - re-exported
import y  # noqa: F401
import z  # noqa
a = f()  # type: ignore[attr-defined]
b = f()  # type: ignore[attr-defined]  # trame's stubs omit it
c = f()  # pyright: ignore[reportGeneralTypeIssues]
if TYPE_CHECKING:  # pragma: no cover
    pass
if d:  # pragma: no cover
    pass
if e:  # pragma: no cover - only without pandas
    pass
s = "# noqa"
g = 1  # pragma: no mutate
h = 2  # pragma: no mutate - an unused default, no test can see it
'''


def test_unexplained_suppressions_finds_each_kind():
    assert unexplained_suppressions(SUPPRESSIONS) == [
        (3, "# noqa without a reason after it"),
        (4, "a blanket # noqa: name the rule and why"),
        (5, "# type/pyright: ignore without a reason after it"),
        (7, "# type/pyright: ignore without a reason after it"),
        (10, "# pragma: no cover without a reason after it"),
        (15, "# pragma: no mutate without a reason after it"),
    ]


FILTERS = '''
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
with warnings.catch_warnings():
    # The optimizer warns at a bound this test puts it on.
    warnings.filterwarnings("ignore", "bound", RuntimeWarning)
# The fit warns about the bound it is meant to reach.
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
warnings.simplefilter("ignore")  # expected: a deprecated keyword
warnings.simplefilter("error")
'''


def test_unexplained_warning_filters_wants_a_comment_beside_the_filter():
    assert unexplained_warning_filters(FILTERS) == [4]


HANDLERS = '''
try:
    f()
except Exception:
    pass
try:
    f()
except:
    g()
try:
    f()
except (ValueError, BaseException) as e:
    log(e)
try:
    f()
except Exception as e:
    raise RuntimeError("clearer") from e
try:
    f()
except Exception:
    cleanup()
    raise
try:
    f()
except ValueError:
    pass
'''


def test_broad_excepts_counts_only_the_swallowing_broad_handlers():
    assert broad_excepts(HANDLERS) == [4, 8, 12]


def test_broad_except_problems():
    counts = {"a.py": 2, "b.py": 1, "new.py": 1}
    recorded = {"a.py": 2, "b.py": 3, "gone.py": 1}
    problems = broad_except_problems(counts, recorded)
    assert problems[0].startswith("b.py now has 1, below its recorded 3: set its entry to 1")
    assert problems[1].startswith("gone.py now has 0, below its recorded 1: delete its entry")
    assert problems[2].startswith("new.py has 1 except clauses that catch Exception")
    assert len(problems) == 3
