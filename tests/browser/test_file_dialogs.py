"""Open and Save through the application window's file dialogs, in the page.

In the window, pywebview gives the page ``window.pywebview.api`` (the editor's
``window.Dialogs``) and announces it with a ``pywebviewready`` event. Chromium
has no pywebview, so a test puts a stand-in there, answering with the path a
user would have chosen, and records what the page asked for.
"""

import re

import pytest

from .conftest import messages, record_messages

sync_api = pytest.importorskip("playwright.sync_api")
expect = sync_api.expect

PATH_FIELD = "path/to/flowsheet.yaml"


def _in_window(page, answer):
    """Give the page a stand-in for the window's dialogs that answers
    ``answer`` (a path, or ``None`` for a cancelled dialog), after the page has
    mounted, as pywebview may."""
    page.evaluate(
        """(answer) => {
            window.asked = [];
            window.pywebview = {api: {choose_file: (purpose, current) => {
                window.asked.push([purpose, current]);
                return Promise.resolve(answer);
            }}};
            window.dispatchEvent(new Event('pywebviewready'));
        }""",
        answer,
    )
    expect(page.get_by_role("button", name="Save as")).to_be_visible()


def _asked(page):
    return page.evaluate("window.asked")


def test_save_with_no_file_asks_the_window_where_to_keep_it(page, tmp_path):
    chosen = tmp_path / "bsm1" / "chosen.yaml"
    _in_window(page, str(chosen))
    page.get_by_placeholder(PATH_FIELD).fill("")
    page.get_by_role("button", name="Save", exact=True).click()
    expect(page.get_by_placeholder(PATH_FIELD)).to_have_value(str(chosen))
    assert chosen.exists()
    assert _asked(page) == [["save", ""]]


def test_save_as_starts_from_the_flowsheets_file_and_saves_where_chosen(page, tmp_path):
    spec = tmp_path / "bsm1" / "flowsheet.yaml"
    copy = tmp_path / "bsm1" / "copy.yaml"
    _in_window(page, str(copy))
    page.get_by_role("button", name="Save as").click()
    expect(page.get_by_placeholder(PATH_FIELD)).to_have_value(str(copy))
    assert copy.exists()
    assert _asked(page) == [["save", str(spec)]]


def test_save_as_replaces_a_file_the_dialog_confirmed(page, tmp_path):
    """The computer's dialog asked whether to replace it, so it is replaced."""
    taken = tmp_path / "bsm1" / "taken.yaml"
    taken.write_text("# replaced\n")
    _in_window(page, str(taken))
    record_messages(page)
    page.get_by_role("button", name="Save as").click()
    page.wait_for_function("() => window.akMessages.length > 0")
    assert messages(page) == [f"saved {taken}"]
    assert "units:" in taken.read_text()


def test_save_with_a_file_saves_without_a_dialog(page, tmp_path):
    spec = tmp_path / "bsm1" / "flowsheet.yaml"
    _in_window(page, None)
    record_messages(page)
    page.get_by_role("button", name="Save", exact=True).click()
    page.wait_for_function("() => window.akMessages.length > 0")
    assert messages(page) == [f"saved {spec}"]
    assert _asked(page) == []


def test_open_asks_the_window_and_a_cancelled_dialog_changes_nothing(page, tmp_path):
    spec = tmp_path / "bsm1" / "flowsheet.yaml"
    text = spec.read_text()
    dosed = spec.with_name("dosed.yaml")
    dosed.write_text(
        text.replace("\nunits:\n", "\nunits:\n  dose:\n    kind: dosing\n    flow: 2.0\n")
    )
    _in_window(page, None)
    page.get_by_role("button", name="Open", exact=True).click()
    expect(page.get_by_placeholder(PATH_FIELD)).to_have_value(str(spec))
    expect(page.get_by_text(re.compile(r"^10 units · 11 connections"))).to_be_visible()
    _in_window(page, str(dosed))
    page.get_by_role("button", name="Open", exact=True).click()
    expect(page.get_by_text(re.compile(r"^11 units · 11 connections"))).to_be_visible()
    expect(page.get_by_placeholder(PATH_FIELD)).to_have_value(str(dosed))
    assert _asked(page) == [["open", str(spec)]]


def test_a_browser_tab_keeps_the_typed_path_and_has_no_save_as(page):
    expect(page.get_by_role("button", name="Open", exact=True)).to_be_visible()
    expect(page.get_by_role("button", name="Save as")).to_have_count(0)
