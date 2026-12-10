"""New project, in the page: the dialog's template choice and folder reach
Python, a refusal shows in the dialog, and in the application window the
folder can be chosen with the computer's folder dialog."""

import pytest

from .conftest import checks_finished

expect = pytest.importorskip("playwright.sync_api").expect


def _dialog(page):
    page.get_by_role("button", name="New project").click()
    dialog = page.locator(".v-dialog")
    expect(dialog.get_by_role("button", name="Create")).to_be_visible()
    return dialog


def test_a_chosen_template_is_started_in_the_typed_folder_and_shown(page, tmp_path):
    folder = tmp_path / "plant two"
    dialog = _dialog(page)
    expect(
        dialog.get_by_label("BSM1 — 10 units · asm1 · 2 studies: dry_weather, steady")
    ).to_be_checked()
    dialog.get_by_label(
        "BSM2 — 18 units · asm1_bsm2, adm1 · 2 studies: dry_weather, steady"
    ).check()
    dialog.get_by_label("Project folder").fill(str(folder))
    dialog.get_by_role("button", name="Create").click()
    expect(page.locator(".vue-flow__node")).to_have_count(18)
    expect(page.get_by_placeholder("path/to/flowsheet.yaml")).to_have_value(
        str(folder / "flowsheet.yaml")
    )
    assert (folder / "models" / "asm1_bsm2.yaml").is_file()
    checks_finished(page)
    page.get_by_role("tab", name="Studies").click()
    expect(page.get_by_text("steady", exact=True)).to_be_visible()


def test_a_refusal_shows_in_the_dialog_with_the_folder_kept(page, tmp_path):
    """The page's own project holds the BSM1 template's files."""
    taken = tmp_path / "bsm1"
    dialog = _dialog(page)
    dialog.get_by_label("Project folder").fill(str(taken))
    dialog.get_by_role("button", name="Create").click()
    expect(
        dialog.get_by_text("already holds studies/dry_weather, studies/steady, flowsheet.yaml")
    ).to_be_visible()
    expect(dialog.get_by_label("Project folder")).to_have_value(str(taken))
    expect(page.locator(".vue-flow__node")).to_have_count(10)


def test_in_the_window_choose_fills_the_folder_from_the_folder_dialog(page, tmp_path):
    chosen = tmp_path / "chosen"
    page.evaluate(
        """(answer) => {
            window.asked = [];
            window.pywebview = {api: {choose_file: (purpose, current) => {
                window.asked.push([purpose, current]);
                return Promise.resolve(answer);
            }}};
            window.dispatchEvent(new Event('pywebviewready'));
        }""",
        str(chosen),
    )
    dialog = _dialog(page)
    dialog.get_by_label("Project folder").fill(str(tmp_path / "typed"))
    dialog.get_by_role("button", name="Choose…").click()
    expect(dialog.get_by_label("Project folder")).to_have_value(str(chosen))
    assert page.evaluate("window.asked") == [["folder", str(tmp_path / "typed")]]
    dialog.get_by_role("button", name="Create").click()
    expect(page.get_by_placeholder("path/to/flowsheet.yaml")).to_have_value(
        str(chosen / "flowsheet.yaml")
    )
