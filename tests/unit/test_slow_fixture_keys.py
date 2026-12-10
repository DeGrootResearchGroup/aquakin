"""A test is marked slow by the slow fixture it uses, found where it is defined.

``tests/conftest.py`` lists each slow plant fixture as ``<file>::<name>``, so a
cheap fixture that happens to share a slow one's name, or a parametrize
argname that does, leaves its test in the fast tier.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.conftest import _SLOW_PLANT_FIXTURES, fixture_keys

ROOT = Path(__file__).parents[2]
HERE = "tests/unit/test_slow_fixture_keys.py"


@pytest.fixture
def evaluated():
    """A cheap fixture named like ``test_bsm2_evaluation``'s slow one."""
    return 1.0


def test_a_fixture_named_like_a_slow_one_is_not_slow(evaluated, request):
    assert fixture_keys(request.node, ROOT) >= {f"{HERE}::evaluated"}
    assert request.node.get_closest_marker("slow") is None


@pytest.mark.parametrize("steady", [1])
def test_a_parametrize_argname_named_like_a_slow_fixture_is_not_slow(steady, request):
    assert not _SLOW_PLANT_FIXTURES & fixture_keys(request.node, ROOT)
    assert request.node.get_closest_marker("slow") is None


def test_the_key_is_the_file_that_defines_the_fixture():
    """The last definition of a name is the one in effect (a module's fixture
    overrides a conftest's), and a function item without fixture information
    has no keys."""
    shadowed = SimpleNamespace(func=test_the_key_is_the_file_that_defines_the_fixture)
    in_effect = SimpleNamespace(func=fixture_keys)
    item = SimpleNamespace(
        _fixtureinfo=SimpleNamespace(name2fixturedefs={"x": [shadowed, in_effect]})
    )
    assert fixture_keys(item, ROOT) == {"tests/conftest.py::x"}
    assert fixture_keys(SimpleNamespace(), ROOT) == set()


def _fixtures_defined(path: Path) -> set[str]:
    """The names of the functions decorated as fixtures in ``path``."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                if isinstance(target, ast.Attribute) and target.attr == "fixture":
                    names.add(node.name)
    return names


@pytest.mark.parametrize("entry", sorted(_SLOW_PLANT_FIXTURES))
def test_each_slow_entry_names_a_fixture_its_file_defines(entry):
    """A stale entry (a moved or renamed fixture) would defer nothing."""
    file, _, name = entry.partition("::")
    assert name in _fixtures_defined(ROOT / file)
