"""The model panel in the page: a rate edited, its error placed, and the edit
saved as a new model of the project.

The draft is edited in the browser and sent when a field loses focus, so what
this pins is that the page's draft reaches Python, Python's answers come back
beside the text without redrawing it, and Apply's dialog writes the files.
"""

import re

import pytest
import yaml

sync_api = pytest.importorskip("playwright.sync_api")
expect = sync_api.expect


def test_a_rate_is_edited_its_error_shown_and_the_edit_saved_as_a_new_model(page, tmp_path):
    page.get_by_role("tab", name="Model").click()
    decay = page.locator(".ak-reaction").filter(has_text="decay_heterotrophs").first
    rate = decay.locator(".ak-rate input")
    expect(rate).to_have_value("rho_hetero_decay")

    rate.fill("bH * ([XB_H]")
    rate.press("Tab")  # the draft is sent as the field loses focus
    expect(decay.get_by_text(re.compile(r"at position 12"))).to_be_visible()
    expect(decay.locator(".ak-pointer")).to_have_text("bH * ([XB_H]\n            ^")
    expect(page.get_by_role("button", name="Apply", exact=True)).to_be_disabled()

    rate.fill("2 * bH * [XB_H]")
    rate.press("Tab")
    expect(page.get_by_text("aquakin loaded and compiled the edited model.")).to_be_visible()
    expect(decay.get_by_text("species XB_H · parameters bH")).to_be_visible()
    expect(rate).to_have_value("2 * bH * [XB_H]")  # the answers left the typing alone

    page.get_by_role("button", name="Apply", exact=True).click()
    dialog = page.get_by_role("dialog")
    expect(dialog.get_by_label("name of the new model")).to_have_value("asm1_bsm1")
    expect(dialog.locator(".ak-dialog-unit")).to_have_count(10)
    dialog.get_by_role("button", name="Save new model").click()
    expect(dialog).to_be_hidden()

    page.get_by_role("tab", name="Spec").click()
    expect(page.locator("#app pre")).to_contain_text("source: models/asm1_bsm1.yaml")
    model = yaml.safe_load((tmp_path / "bsm1" / "models" / "asm1_bsm1.yaml").read_text())
    assert model["model"] == {"name": "asm1_bsm1", "extends": "asm1"}
    assert model["reactions"] == [{"name": "decay_heterotrophs", "rate": "2 * bH * [XB_H]"}]
    spec = yaml.safe_load((tmp_path / "bsm1" / "flowsheet.yaml").read_text())
    assert {u["model"] for u in spec["units"].values()} == {"asm1_bsm1"}


def test_the_matrix_shows_each_coefficient_as_written_or_as_its_value(page):
    page.get_by_role("tab", name="Model").click()
    page.locator(".ak-matrix-open").click()
    dialog = page.get_by_role("dialog")
    expect(dialog.get_by_text("asm1 as a Petersen matrix")).to_be_visible()
    # As written, the matrix is the draft, a box per coefficient.
    expect(dialog.locator(".ak-grid-row")).to_have_count(8)
    growth = dialog.locator(".ak-grid-row").filter(has_text="aerobic_growth_heterotrophs")
    ss = growth.locator(".ak-grid-cell").nth(1)  # SS, the second species
    expect(ss).to_have_value("-1 / Y_H")
    expect(ss).to_have_attribute("title", "= -1.493")
    expect(growth.locator(".ak-grid-rate")).to_have_value("rho_hetero_aerobic")

    dialog.locator(".ak-matrix-values").click()
    expect(dialog.locator(".ak-matrix-row")).to_have_count(8)
    growth = dialog.locator(".ak-matrix-row").filter(has_text="aerobic_growth_heterotrophs")
    ss = growth.locator(".ak-matrix-cell").nth(1)
    expect(ss).to_have_text("-1.493")
    expect(ss).to_have_attribute("title", "-1 / Y_H")
    expect(growth.locator(".ak-matrix-cell").first).to_have_text("")  # SI: not changed
    expect(growth.locator(".ak-matrix-rate")).to_have_text("rho_hetero_aerobic")

    dialog.get_by_role("button", name="Close").click()
    expect(dialog).to_be_hidden()


def test_the_matrix_edits_coefficients_and_reactions_and_saves_them(page, tmp_path):
    """A box typed into reaches Python's draft when it loses focus, an error
    comes back on its box, and Apply in the matrix saves every kind of edit."""
    page.get_by_role("tab", name="Model").click()
    page.locator(".ak-matrix-open").click()
    dialog = page.get_by_role("dialog")
    rows = dialog.locator(".ak-grid-row")
    expect(rows).to_have_count(8)
    species = [t.strip() for t in dialog.locator("thead th div:first-child").all_inner_texts()]

    def cell(row, name):
        return rows.nth(row).locator(".ak-grid-cell").nth(species.index(name))

    so = cell(6, "SO")  # hydrolysis_organics, which does not name SO
    so.fill("1 / Y_H +")
    so.press("Tab")
    expect(so).to_have_attribute("title", re.compile("Expected"))
    expect(dialog.locator(".ak-matrix-apply")).to_be_disabled()
    so.fill("-0.1")
    so.press("Tab")
    expect(so).to_have_attribute("title", "")
    # The panel shows the coefficient the matrix gave, under its species.
    hydrolysis = page.locator(".ak-reaction").filter(has_text="hydrolysis_organics").first
    expect(hydrolysis.get_by_label("SO", exact=True)).to_have_value("-0.1")

    rows.nth(4).locator(".ak-grid-remove").click()  # decay_autotrophs
    expect(rows).to_have_count(7)
    dialog.locator(".ak-matrix-add").click()
    expect(rows).to_have_count(8)
    new = rows.nth(7)
    new.locator(".ak-grid-name").fill("ammonia_stripping")
    new.locator(".ak-grid-rate").fill("k_strip * [SNH]")
    cell(7, "SNH").fill("-1")
    cell(7, "SNH").press("Tab")
    dialog.locator(".ak-offer").filter(has_text="k_strip").click()
    parameter = dialog.locator(".ak-matrix-parameter")
    expect(parameter).to_have_count(1)
    parameter.get_by_label("value").fill("2.5")
    parameter.get_by_label("value").press("Tab")
    expect(dialog.locator(".ak-matrix-apply")).to_be_enabled()

    dialog.locator(".ak-matrix-apply").click()
    page.get_by_role("button", name="Save new model").click()
    expect(page.get_by_text("asm1_bsm1 as a Petersen matrix")).to_be_visible()
    model = yaml.safe_load((tmp_path / "bsm1" / "models" / "asm1_bsm1.yaml").read_text())
    assert model == {
        "model": {"name": "asm1_bsm1", "extends": "asm1"},
        "parameters": {"k_strip": {"value": 2.5}},
        "reactions": [
            {"name": "hydrolysis_organics", "stoichiometry": {"SO": -0.1}},
            {"name": "ammonia_stripping", "rate": "k_strip * [SNH]",
             "stoichiometry": {"SNH": -1.0}},
        ],
        "remove": {"reactions": ["decay_autotrophs"]},
    }
