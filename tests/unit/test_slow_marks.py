"""Slowness is marked per test, never for a whole module or class.

A module-level ``pytestmark = pytest.mark.slow`` (or ``@pytest.mark.slow`` on a
test class) also marks every test the file gains later, however cheap, and keeps
it off every PR: ``test_biofilm.py`` once hid eight 2-5 s tests that were the only
tests of their code paths. ``.claude/rules/tests.md`` (*Tiers*) states the rule;
this check enforces it.
"""

import ast
from pathlib import Path

TESTS = Path(__file__).parents[1]


def _marks_slow(node: ast.AST) -> bool:
    """Whether an expression mentions ``pytest.mark.slow``."""
    return any(
        isinstance(n, ast.Attribute)
        and n.attr == "slow"
        and isinstance(n.value, ast.Attribute)
        and n.value.attr == "mark"
        for n in ast.walk(node)
    )


def group_slow_marks(source: str) -> list[int]:
    """
    The lines that mark a whole module or class ``slow``.

    Parameters
    ----------
    source : str
        A test module's source.

    Returns
    -------
    list of int
        The line of each module-level ``pytestmark`` assignment and each class
        decorator that applies ``pytest.mark.slow``.
    """
    lines = []
    for node in ast.parse(source).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {t.id for t in targets if isinstance(t, ast.Name)}
            if "pytestmark" in names and node.value is not None and _marks_slow(node.value):
                lines.append(node.lineno)
        elif isinstance(node, ast.ClassDef):
            lines += [d.lineno for d in node.decorator_list if _marks_slow(d)]
    return lines


def test_the_check_finds_a_module_or_class_mark():
    source = (
        "import pytest\n"
        "pytestmark = [pytest.mark.slow, pytest.mark.filterwarnings('x')]\n"
        "@pytest.mark.slow\n"
        "class TestA:\n"
        "    pytestmark = pytest.mark.slow\n"
        "@pytest.mark.slow\n"
        "def test_b(): pass\n"
        "@pytest.mark.parametrize('x', [pytest.param(1, marks=pytest.mark.slow)])\n"
        "def test_c(x): pass\n"
    )
    # The class body's own ``pytestmark`` is not looked into: the decorator
    # above it is already reported.
    assert group_slow_marks(source) == [2, 3]
    assert group_slow_marks("import pytest\npytestmark = pytest.mark.validation\n") == []


def test_no_test_module_marks_a_whole_module_or_class_slow():
    found = {
        str(path.relative_to(TESTS.parent)): lines
        for path in sorted(TESTS.rglob("*.py"))
        if (lines := group_slow_marks(path.read_text()))
    }
    assert not found, (
        "mark each slow test with @pytest.mark.slow instead of the whole module or "
        f"class (.claude/rules/tests.md, Tiers): {found}"
    )
