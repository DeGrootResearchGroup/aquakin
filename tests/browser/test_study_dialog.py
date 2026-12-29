"""The study dialog and the unit form, observed in the page.

The study draft is nested, and the page does not redraw on a nested change:
rows added or removed, and a stream chosen in a row, reach the page only
because each edit reassigns the draft. These tests fail when one of them does
not (the rule in ``.claude/rules/ui.md``).
"""

import re

import pytest
import yaml

from aquakin.study import plant_choices

from .conftest import worker_answered

expect = pytest.importorskip("playwright.sync_api").expect


def _new_study(page):
    """Open the New study dialog, once Python has answered: it reads the study
    form and builds the plant for the dialog's choices first."""
    page.get_by_role("tab", name="Studies").click()
    page.get_by_role("button", name="New study").click()
    worker_answered(page, "study_dialog_open")
    dialog = page.locator(".v-dialog")
    expect(dialog.get_by_role("button", name="Create")).to_be_visible()
    return dialog


def _choose(page, field, option):
    """Open a select or combobox and click one of its options."""
    field.click()
    page.locator(".v-overlay--active .v-list-item-title").get_by_text(option, exact=True).click()


def _row(dialog, page, i):
    """The remove button of the ``i``-th measured-channel row."""
    rows = dialog.locator(".d-flex.ga-2.mb-1").filter(has=page.get_by_label("Stream", exact=True))
    return rows.nth(i).locator("button.v-btn")


def _select(dialog, label):
    """A select's field, which takes the click its input would not (it covers it)."""
    return dialog.locator(".v-field").filter(has=dialog.page.get_by_label(label, exact=True))


def _options(page, field):
    """The options a select or combobox offers, as listed when it opens."""
    field.click()
    items = page.locator(".v-overlay--active .v-list-item-title")
    items.first.wait_for()
    texts = items.all_inner_texts()
    page.keyboard.press("Escape")
    return texts


#: Longer than the 5 s Playwright gives an ``expect`` by default.
SLOW_ANSWER_MS = 6_000


def test_new_study_opens_when_pythons_answer_arrives_however_late(page, relay):
    """The New study dialog opens when Python's answer reaches the page, here
    held past Playwright's default wait: :func:`_new_study` waits on the
    editor's state, not on a timer the worker's plant build can outlast
    (#1514)."""
    page.get_by_role("tab", name="Studies").click()
    expect(page.get_by_role("button", name="New study")).to_be_enabled()
    relay.delay(page, SLOW_ANSWER_MS)
    dialog = _new_study(page)
    expect(dialog.get_by_text("New study", exact=True)).to_be_visible()
    expect(dialog.get_by_label("Name")).to_have_value("")


def test_stream_rows_appear_go_and_offer_their_streams_channels(page, tmp_path):
    """Adding and removing a measured-channel row redraws the dialog; a row's
    channels are the ones aquakin offers for the stream chosen in it; and
    Create writes what the rows hold."""
    project = tmp_path / "bsm1"
    dialog = _new_study(page)
    dialog.get_by_label("Name").fill("measured")
    stream = dialog.get_by_label("Stream", exact=True)
    channels = dialog.get_by_label(re.compile(r"^Channels"))

    dialog.get_by_role("button", name="Add a stream").click()
    expect(stream).to_have_count(1)
    dialog.get_by_role("button", name="Add a stream").click()
    expect(stream).to_have_count(2)
    _row(dialog, page, 1).click()
    expect(stream).to_have_count(1)

    _choose(page, stream, "effluent")
    spec = yaml.safe_load((project / "flowsheet.yaml").read_text())
    offered = plant_choices(spec, base_dir=project)["channels"]["effluent"]
    assert _options(page, channels) == offered
    _choose(page, channels, "SNH")
    _choose(page, channels, "TSS")
    page.keyboard.press("Escape")

    dialog.get_by_role("button", name="Create").click()
    expect(dialog).to_have_count(0)
    written = yaml.safe_load((project / "studies" / "measured" / "study.yaml").read_text())
    assert written["study"]["observables"] == [{"stream": "effluent", "channels": ["SNH", "TSS"]}]


def test_a_new_row_starts_empty_after_another_was_removed(page):
    """Removing a row and adding one gives an empty row, not the removed
    row's values (the rows are keyed by position)."""
    dialog = _new_study(page)
    stream = dialog.get_by_label("Stream", exact=True)
    dialog.get_by_role("button", name="Add a stream").click()
    _choose(page, stream, "effluent")
    _row(dialog, page, 0).click()
    expect(stream).to_have_count(0)
    dialog.get_by_role("button", name="Add a stream").click()
    expect(stream).to_have_count(1)
    expect(stream).to_have_value("")


def test_a_fields_help_is_shown_in_the_fixed_panel_and_apply_does_not_move(page):
    """Focusing a field shows its help in the panel below the form; leaving the
    field (as pressing Apply does) does not move Apply, so the press and the
    release land on it and the typed value is applied."""
    page.locator('.vue-flow__node[data-id="tank1"]').click()
    apply = page.get_by_role("button", name="Apply")
    before = apply.bounding_box()
    volume = page.get_by_label("volume *")
    volume.click()
    panel = page.locator(".v-sheet.text-caption")
    expect(panel).to_have_text(re.compile(r"^Volume \*\s*Tank liquid volume \(m³\)\.$"))
    assert apply.bounding_box() == before
    volume.fill("1250")
    apply.click()
    expect(page.locator('.vue-flow__node[data-id="tank1"]').locator(".ak-summary")).to_have_text(
        "volume 1250"
    )
    assert apply.bounding_box() == before


def test_an_evaluations_limits_and_prices_are_edited_in_rows(page, tmp_path):
    """A limit row offers the channels of its stream and shows the percentile
    only for a percentile limit; a price row offers the prices aquakin names;
    Create writes what the rows hold."""
    project = tmp_path / "bsm1"
    dialog = _new_study(page)
    dialog.get_by_label("Name").fill("permit")
    _choose(page, _select(dialog, "Kind"), "Evaluation")
    dialog.locator("#study-simulation").fill("two-weeks")

    dialog.get_by_role("button", name="Add a limit").click()
    percentile = dialog.get_by_label("Percentile", exact=True)
    expect(percentile).to_have_count(0)
    _choose(page, dialog.get_by_label("Channel", exact=True), "TSS")
    dialog.get_by_label("Limit", exact=True).fill("25")
    _choose(page, _select(dialog, "Statistic"), "percentile")
    expect(percentile).to_have_count(1)
    percentile.fill("95")

    dialog.get_by_role("button", name="Add a price").click()
    price = _select(dialog, "Price")
    assert _options(page, price)[:2] == ["currency", "energy_price"]
    _choose(page, price, "energy_price")
    expect(dialog.get_by_text("per kWh; 0.12 if not given")).to_have_count(1)
    dialog.get_by_label("Value", exact=True).fill("0.12")

    dialog.get_by_role("button", name="Create").click()
    expect(dialog).to_have_count(0)
    written = yaml.safe_load((project / "studies" / "permit" / "study.yaml").read_text())
    assert written["study"] == {
        "kind": "evaluate",
        "simulation": "two-weeks",
        "limits": [
            {"stream": "effluent", "channel": "TSS", "max": 25.0, "basis": "percentile", "q": 95.0}
        ],
        "costs": {"energy_price": 0.12},
    }


def test_scenarios_and_a_sweep_are_edited_in_rows(page, tmp_path):
    """A scenario row takes a name and rows of a parameter's value, offering the
    plant's parameters; a sweep row a parameter and a grid or a list; Create
    writes what the rows hold."""
    project = tmp_path / "bsm1"
    dialog = _new_study(page)
    dialog.get_by_label("Name").fill("options")
    _choose(page, _select(dialog, "Kind"), "Scenarios")

    dialog.get_by_role("button", name="Add a scenario").click()
    dialog.get_by_label("Scenario", exact=True).fill("aerated")
    dialog.get_by_role("button", name="Add a value").click()
    parameter = dialog.get_by_label("Parameter", exact=True)
    offered = _options(page, parameter)
    kla = next(p for p in offered if p.endswith(".kla"))
    _choose(page, parameter, kla)
    dialog.get_by_label("Value", exact=True).fill("240")

    dialog.get_by_role("button", name="Create").click()
    expect(dialog).to_have_count(0)
    written = yaml.safe_load((project / "studies" / "options" / "study.yaml").read_text())
    assert written["study"] == {"kind": "scenarios", "scenarios": {"aerated": {kla: 240.0}}}


def test_a_sweep_row_switches_between_a_grid_and_a_list(page, tmp_path):
    project = tmp_path / "bsm1"
    dialog = _new_study(page)
    dialog.get_by_label("Name").fill("sweep")
    _choose(page, _select(dialog, "Kind"), "Scenarios")

    dialog.get_by_role("button", name="Add a swept parameter").click()
    parameter = dialog.get_by_label("Parameter", exact=True)
    kla = next(p for p in _options(page, parameter) if p.endswith(".kla"))
    _choose(page, parameter, kla)
    dialog.get_by_label("Values, separated by commas", exact=True).fill("60, 120")
    dialog.get_by_role("button", name="Evenly spaced").click()
    expect(dialog.get_by_label("Values, separated by commas", exact=True)).to_have_count(0)
    # The swept parameter's own row: the evaluation window has a From / To too.
    row = dialog.locator(".v-sheet").filter(has=page.get_by_label("Parameter", exact=True))
    row.get_by_label("From", exact=True).fill("60")
    row.get_by_label("To", exact=True).fill("240")
    row.get_by_label("How many", exact=True).fill("4")

    dialog.get_by_role("button", name="Create").click()
    expect(dialog).to_have_count(0)
    written = yaml.safe_load((project / "studies" / "sweep" / "study.yaml").read_text())
    assert written["study"] == {
        "kind": "scenarios",
        "sweep": {kla: {"start": 60.0, "stop": 240.0, "num": 4}},
    }


def test_an_influent_table_is_chosen_in_a_row_and_copied_in(page, tmp_path):
    """An influent row offers the flowsheet's influents; Create writes the
    influent and its table, copied into the study."""
    project = tmp_path / "bsm1"
    table = tmp_path / "dry.csv"
    table.write_text("t,Q\n0,18446\n1,18446\n")
    dialog = _new_study(page)
    dialog.get_by_label("Name").fill("dry")

    dialog.get_by_role("button", name="Add an influent table").click()
    influent = _select(dialog, "Influent")
    spec = yaml.safe_load((project / "flowsheet.yaml").read_text())
    offered = plant_choices(spec, base_dir=project)["influents"]
    assert _options(page, influent) == offered
    _choose(page, influent, offered[0])
    dialog.get_by_label("Table (CSV)", exact=True).fill(str(table))

    dialog.get_by_role("button", name="Create").click()
    expect(dialog).to_have_count(0)
    folder = project / "studies" / "dry"
    written = yaml.safe_load((folder / "study.yaml").read_text())
    assert written["study"]["influents"] == {offered[0]: "dry.csv"}
    assert (folder / "dry.csv").read_text() == table.read_text()


def test_a_scenarios_own_influent_table_is_chosen_in_its_card_and_copied_in(page, tmp_path):
    """A scenario's card has influent rows of its own, offering the flowsheet's
    influents; Create writes the table under that scenario, copied into the study."""
    project = tmp_path / "bsm1"
    table = tmp_path / "storm.csv"
    table.write_text("t,Q\n0,40000\n1,40000\n")
    dialog = _new_study(page)
    dialog.get_by_label("Name").fill("storm")
    _choose(page, _select(dialog, "Kind"), "Scenarios")

    dialog.get_by_role("button", name="Add a scenario").click()
    dialog.get_by_label("Scenario", exact=True).fill("storm")
    card = dialog.locator(".v-sheet", has=page.get_by_label("Scenario", exact=True))
    card.get_by_role("button", name="Add an influent table").click()
    influent = _select(card, "Influent")
    spec = yaml.safe_load((project / "flowsheet.yaml").read_text())
    offered = plant_choices(spec, base_dir=project)["influents"]
    assert _options(page, influent) == offered
    _choose(page, influent, offered[0])
    card.get_by_label("Table (CSV)", exact=True).fill(str(table))

    dialog.get_by_role("button", name="Create").click()
    expect(dialog).to_have_count(0)
    folder = project / "studies" / "storm"
    written = yaml.safe_load((folder / "study.yaml").read_text())
    assert written["study"] == {
        "kind": "scenarios",
        "scenarios": {"storm": {"influents": {offered[0]: "storm.csv"}}},
    }
    assert (folder / "storm.csv").read_text() == table.read_text()


def _study_card(page, name):
    """A study's card on the Studies tab, found by its name."""
    return page.locator(".v-card").filter(has=page.get_by_text(name, exact=True)).filter(
        has=page.get_by_role("button", name="Rename")
    )


def test_a_study_is_renamed_as_typed_and_deleted_to_the_trash(page, tmp_path):
    """The name typed in Rename's question reaches aquakin (it is page state the
    question sets), and Delete moves the study to the project's trash."""
    project = tmp_path / "bsm1"
    page.get_by_role("tab", name="Studies").click()
    _study_card(page, "dry_weather").get_by_role("button", name="Rename").click()
    dialog = page.locator(".v-dialog")
    name = dialog.get_by_label("New name")
    expect(name).to_have_value("dry_weather")
    expect(dialog.get_by_role("button", name="Copy first")).to_have_count(0)
    name.fill("dry")
    dialog.get_by_role("button", name="Rename").click()
    expect(_study_card(page, "dry")).to_have_count(1)
    assert (project / "studies" / "dry" / "study.yaml").is_file()

    _study_card(page, "dry").get_by_role("button", name="Delete").click()
    expect(dialog.get_by_text("Delete dry?")).to_be_visible()
    dialog.get_by_role("button", name="Delete").click()
    expect(_study_card(page, "dry")).to_have_count(0)
    assert [p.name.split("-")[0] for p in (project / "trash").iterdir()] == ["dry"]
