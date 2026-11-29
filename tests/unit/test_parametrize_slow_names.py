"""No ``parametrize`` argname shares a name with a slow plant fixture.

``tests/conftest.py`` marks a test ``slow`` when its ``fixturenames`` meet
``_SLOW_PLANT_FIXTURES``, and pytest lists a test's parametrize argnames among
its ``fixturenames``. So an argname that happens to equal one of those fixture
names (``steady``, say) marks a fast test slow, and the fast tier stops running
it without any sign. This module walks ``tests/`` with ``ast`` and refuses such
an argname. Everything here is AST processing: no JAX, no ``aquakin`` import.
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]


def slow_plant_fixtures(conftest: Path) -> frozenset[str]:
    """The names in ``_SLOW_PLANT_FIXTURES``, read from ``conftest`` by AST.

    Parameters
    ----------
    conftest : Path
        The ``conftest.py`` that assigns ``_SLOW_PLANT_FIXTURES = frozenset({...})``.

    Returns
    -------
    frozenset[str]
        The fixture names.

    Raises
    ------
    LookupError
        If the file has no such assignment.
    """
    for node in ast.walk(ast.parse(conftest.read_text())):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_SLOW_PLANT_FIXTURES" for t in node.targets
        ):
            value = node.value
            if isinstance(value, ast.Call):  # frozenset({...})
                value = value.args[0]
            return frozenset(ast.literal_eval(value))
    raise LookupError(f"no _SLOW_PLANT_FIXTURES assignment in {conftest}")


def _argnames(call: ast.Call) -> list[str]:
    """The argnames of one ``parametrize(...)`` call (string or sequence form)."""
    node = call.args[0] if call.args else None
    for kw in call.keywords:
        if kw.arg == "argnames":
            node = kw.value
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [n.strip() for n in node.value.split(",") if n.strip()]
    if isinstance(node, (ast.Tuple, ast.List)):
        return [e.value for e in node.elts if isinstance(e, ast.Constant)]
    return []


def colliding_argnames(tests_dir: Path, slow: frozenset[str]) -> list[str]:
    """Every ``parametrize`` argname under ``tests_dir`` that is in ``slow``.

    Parameters
    ----------
    tests_dir : Path
        The directory to walk (every ``*.py`` below it).
    slow : frozenset[str]
        The slow plant fixture names.

    Returns
    -------
    list[str]
        ``"<file>:<line> <argname>"`` for each collision, the file relative to
        ``tests_dir``'s parent.
    """
    found = []
    for path in sorted(tests_dir.rglob("*.py")):
        rel = path.relative_to(tests_dir.parent).as_posix()
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "parametrize"
            ):
                found += [f"{rel}:{node.lineno} {n}" for n in _argnames(node) if n in slow]
    return found


def test_no_parametrize_argname_is_a_slow_plant_fixture():
    """A parametrize argname equal to a slow plant fixture's name would mark
    the test slow by accident; rename the argname."""
    slow = slow_plant_fixtures(ROOT / "tests" / "conftest.py")
    assert "steady" in slow  # the set was read, not found empty
    assert colliding_argnames(ROOT / "tests", slow) == []


def test_the_check_flags_a_planted_collision(tmp_path):
    """The scan finds a collision in the string form (the old twins test's
    ``"steady, dynamic"``), the sequence form and the ``argnames=`` keyword,
    and passes a name that is not a slow fixture."""
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "conftest.py").write_text('_SLOW_PLANT_FIXTURES = frozenset({"steady", "open_sol"})\n')
    (tests / "test_probe.py").write_text(
        "import pytest\n"
        '@pytest.mark.parametrize("steady, dynamic", [(1, 2)])\n'
        "def test_a(steady, dynamic): pass\n"
        '@pytest.mark.parametrize(("x", "open_sol"), [(1, 2)])\n'
        "def test_b(x, open_sol): pass\n"
        '@pytest.mark.parametrize(argnames="steady", argvalues=[1])\n'
        "def test_c(steady): pass\n"
        '@pytest.mark.parametrize("steady_method", [1])\n'
        "def test_d(steady_method): pass\n"
    )
    slow = slow_plant_fixtures(tests / "conftest.py")
    assert colliding_argnames(tests, slow) == [
        "tests/test_probe.py:2 steady",
        "tests/test_probe.py:4 open_sol",
        "tests/test_probe.py:6 steady",
    ]


def test_a_conftest_without_the_set_is_refused(tmp_path):
    """A conftest that no longer assigns the set fails loudly rather than
    reading as an empty set that no argname can match."""
    conftest = tmp_path / "conftest.py"
    conftest.write_text("SLOW = frozenset()\n")
    with pytest.raises(LookupError, match="no _SLOW_PLANT_FIXTURES assignment"):
        slow_plant_fixtures(conftest)
