"""How the browser tests type while Python's answer is held back, read from their source.

A test that holds Python's messages (``relay.hold()``) watches what the page
does while an answer is on its way, and the unit form takes no input then: it
is ``inert`` until Python's rows arrive (``.claude/rules/ui.md``). Playwright's
``fill`` sets a field's value whether or not the form is ``inert``, so a test
that fills between ``relay.hold()`` and ``relay.release()`` cannot show whether
the form takes input. Such a test types as a person does: a click, which an
``inert`` form refuses, and the keyboard. This reads the source, so it needs no
browser.
"""

import ast
from pathlib import Path

BROWSER_TESTS = Path(__file__).parents[1] / "browser"


def _relay_call(node: ast.AST, name: str) -> bool:
    """Whether ``node`` is the call ``relay.<name>()``."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == name
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "relay"
    )


def fills_while_held(source: str) -> list[tuple[str, int]]:
    """``(function, line)`` of each ``.fill(`` call between a ``relay.hold()``
    and the next ``relay.release()`` (or the end of the function), by line."""
    found = []
    for fn in ast.walk(ast.parse(source)):
        if not isinstance(fn, ast.FunctionDef):
            continue
        calls = sorted(
            (n for n in ast.walk(fn) if isinstance(n, ast.Call)),
            key=lambda n: (n.lineno, n.col_offset),
        )
        held = False
        for call in calls:
            if _relay_call(call, "hold"):
                held = True
            elif _relay_call(call, "release"):
                held = False
            elif held and isinstance(call.func, ast.Attribute) and call.func.attr == "fill":
                found.append((fn.name, call.lineno))
    return found


def test_no_browser_test_fills_a_field_while_an_answer_is_held():
    offending = [
        f"{path.name}:{line} ({name})"
        for path in sorted(BROWSER_TESTS.glob("*.py"))
        for name, line in fills_while_held(path.read_text())
    ]
    assert not offending, (
        "a browser test fills a field while Python's answer is held back; `fill` "
        "writes into an inert form, so type with a click and the keyboard instead: "
        + ", ".join(offending)
    )


def test_the_check_finds_a_fill_while_held_and_only_then():
    source = """
def test_held(page, relay):
    page.get_by_label("a").fill("1")
    relay.hold()
    page.get_by_role("button").click()
    page.get_by_label("a").fill("2")
    relay.release()
    page.get_by_label("a").fill("3")


def test_never_released(page, relay):
    relay.hold()
    field.fill("4")


def test_not_held(page):
    page.get_by_label("a").fill("5")
"""
    assert fills_while_held(source) == [("test_held", 6), ("test_never_released", 13)]
