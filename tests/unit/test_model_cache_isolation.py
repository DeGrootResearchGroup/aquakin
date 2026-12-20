"""Every test that clears ``load_model``'s cache puts it back afterwards.

The session model fixtures hold the cached objects, so a test that leaves the
cache cleared makes a later test in the same worker load a second instance of
a model by name, and ``connect`` refuses the two (#1525). Which test runs after
which depends on how the shards and workers fall, so the failure moved from
run to run; this check refuses the cause instead.
"""

from __future__ import annotations

import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]
FIXTURE = "restored_model_cache"


def _calls_clear(func: ast.AST) -> bool:
    for node in ast.walk(func):
        if isinstance(node, ast.Call):
            target = node.func
            name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", None)
            if name == "clear_model_cache":
                return True
    return False


def clearing_without_restore(source: str) -> list[str]:
    """The functions in ``source`` that call ``clear_model_cache`` without
    taking the ``restored_model_cache`` fixture."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _calls_clear(node):
            args = {a.arg for a in node.args.args + node.args.kwonlyargs}
            if FIXTURE not in args:
                found.append(node.name)
    return found


def test_every_test_that_clears_the_model_cache_restores_it():
    offenders = [
        f"{path.relative_to(TESTS.parent)}::{name}"
        for path in sorted(TESTS.rglob("*.py"))
        for name in clearing_without_restore(path.read_text(encoding="utf-8"))
    ]
    assert not offenders, (
        "These call clear_model_cache() and leave it cleared for the tests after "
        f"them; take the `{FIXTURE}` fixture (tests/conftest.py): {offenders}"
    )


def test_the_check_finds_a_clear_without_the_fixture_and_accepts_one_with_it():
    source = (
        "def test_leaves_it(x):\n    aquakin.clear_model_cache()\n"
        "def test_restores(restored_model_cache):\n    clear_model_cache()\n"
        "def test_other():\n    load_model('asm1')\n"
    )
    assert clearing_without_restore(source) == ["test_leaves_it"]
