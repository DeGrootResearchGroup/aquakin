"""The model panel in the page: a rate edited, its error placed, and the edit
saved as a new model of the project.

The draft is edited in the browser and sent when a field loses focus, so what
this pins is that the page's draft reaches Python, Python's answers come back
beside the text without redrawing it, and Apply's dialog writes the files.
"""

import re

import pytest
import yaml

from tests.helpers import write_benchmark_values_as_own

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


def test_species_are_added_and_removed_and_apply_reports_what_the_flowsheet_loses(page):
    """A chip closed removes a species, a name typed adds one filled in by
    aquakin, the matrix's columns follow, and Apply opens the report."""
    page.get_by_role("tab", name="Model").click()
    page.get_by_role("button", name="Remove XND").click()
    expect(page.locator(".ak-species-removed")).to_have_text("Removed by these edits: XND")
    # A rate still uses an expression of XND: aquakin says so before Apply.
    expect(page.get_by_text(re.compile("'rho_hydrolysis_n' uses XND"))).to_be_visible()
    page.locator(".ak-reaction").filter(has_text="hydrolysis_organic_n").locator(
        ".ak-reaction-remove"
    ).click()

    page.locator(".ak-species-name input").fill("SPO4")
    page.locator(".ak-species-add").click()
    new = page.locator(".ak-new-species")
    expect(new.get_by_label("phase")).to_have_value("soluble")
    expect(new.get_by_label("units")).to_have_value("g_N/m3")  # most of asm1's soluble species
    new.get_by_label("units").fill("g_P/m3")
    new.get_by_label("units").press("Tab")
    expect(page.get_by_text("aquakin loaded and compiled the edited model.")).to_be_visible()

    page.locator(".ak-matrix-open").click()
    header = page.locator(".ak-grid-species")
    expect(header.filter(has_text="SPO4")).to_have_count(1)
    expect(header.filter(has_text="XND")).to_have_count(0)
    page.locator(".ak-matrix").get_by_role("button", name="Close", exact=True).click()
    expect(page.locator(".ak-matrix")).to_be_hidden()

    page.get_by_role("button", name="Apply", exact=True).click()
    dialog = page.get_by_role("dialog")
    expect(dialog.locator(".ak-dialog-drop")).to_contain_text(
        "influent: its composition for XND is dropped"
    )
    expect(dialog.locator(".ak-dialog-block")).to_contain_text(
        "study 'dry_weather': its file dry_weather.csv names XND"
    )
    expect(dialog.get_by_role("button", name="Save new model")).to_be_disabled()


@pytest.mark.parametrize("project", [write_benchmark_values_as_own], indirect=True)
def test_a_published_parameter_set_is_chosen_and_its_values_taken(page):
    page.get_by_role("tab", name="Model").click()
    choice = page.locator(".ak-parameter-set")
    choice.locator(".v-select").click()
    page.get_by_role("option", name=re.compile("petersen_2002_zele")).click()
    expect(choice.locator(".ak-parameter-set-info")).to_contain_text("Petersen et al. (2002)")
    muH = page.locator(".ak-parameter").filter(has_text=re.compile(r"^\s*muH")).first
    expect(muH.locator(".ak-set-value")).to_contain_text("[petersen_2002_zele, at ")

    # This flowsheet has its own values, which go on top of a set's.
    replaced = choice.locator(".ak-parameter-set-replaced")
    expect(replaced).to_contain_text("The flowsheet has its own values for")
    replaced.get_by_role("button", name="Use the set's values").click()
    expect(replaced).to_be_hidden()

    page.get_by_role("tab", name="Spec").click()
    expect(page.locator("#app pre")).to_contain_text("parameter_set: petersen_2002_zele")


@pytest.mark.parametrize("project", [write_benchmark_values_as_own], indirect=True)
def test_a_value_the_flowsheet_replaces_is_shown_and_an_edit_of_it_takes_effect(page, tmp_path):
    """The field holds asm1's muA (0.8) and the BSM1 flowsheet runs 0.5: the
    page says so, and a value typed in the field is the one saved for both."""
    page.get_by_role("tab", name="Model").click()
    notes = page.locator(".ak-own-value")
    expect(notes).to_have_count(19)
    row = page.locator(".ak-parameter").filter(has=page.get_by_text("muA", exact=True))
    expect(row.locator(".ak-own-value")).to_contain_text("The plant uses 0.5, the flowsheet's own")
    row.get_by_label("value").fill("0.4")
    row.get_by_label("value").press("Tab")
    page.get_by_role("button", name="Apply", exact=True).click()
    dialog = page.get_by_role("dialog")
    dialog.get_by_role("button", name="Save new model").click()
    expect(dialog).to_be_hidden()
    expect(row.locator(".ak-own-value")).to_contain_text("The plant uses 0.4")
    spec = yaml.safe_load((tmp_path / "bsm1" / "flowsheet.yaml").read_text())
    assert spec["models"]["asm1_bsm1"]["parameters"]["muA"] == 0.4

    row.get_by_role("button", name="Drop it").click()
    expect(row.locator(".ak-own-value")).to_have_count(0)
    expect(notes).to_have_count(18)


def test_the_models_own_value_is_used_in_place_of_the_sets(page):
    """The field holds asm1's muH (6) and the project's set gives 4: a button
    beside the set's value takes the 6, and dropping it goes back (#2229)."""
    page.get_by_role("tab", name="Model").click()
    row = page.locator(".ak-parameter").filter(has=page.get_by_text("muH", exact=True))
    expect(row.locator(".ak-set-value")).to_contain_text("The parameter set gives 4 [bsm, at 15")
    use = page.get_by_role("button", name="Use the model's value for muH", exact=True)
    use.dblclick()
    own = row.locator(".ak-own-value")
    expect(own).to_contain_text(
        "The plant uses 6.0, the flowsheet's own value, taken at the set's 15 degC."
    )
    expect(use).to_have_count(0)
    expect(row.get_by_label("value", exact=True)).to_be_focused()  # the button went: the row keeps the focus
    page.get_by_title("Undo the last edit of the flowsheet").click()
    expect(own).to_have_count(0)  # one step, though pressed twice

    use.click()
    row.get_by_label("value", exact=True).blur()
    page.get_by_role("button", name="Drop it: muH", exact=True).click()
    expect(own).to_have_count(0)
    expect(row.get_by_label("value", exact=True)).to_be_focused()
    expect(use).to_be_visible()

    # KS is not corrected for temperature: its value is at none.
    page.get_by_role("button", name="Use the model's value for KS", exact=True).click()
    ks = page.locator(".ak-parameter").filter(has=page.get_by_text("KS", exact=True))
    expect(ks.locator(".ak-own-value")).to_contain_text("the flowsheet's own value. A value typed")
