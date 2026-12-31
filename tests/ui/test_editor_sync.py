"""The editor's sync rules (``.claude/rules/ui.md``) that Python owns, driven
through an ``Editor`` without a browser.

The rules that live in the canvas (diffing Python's updates, wire validation on
the handles, no echoes, one removal for a unit and its wires, Delete but not
Backspace) are in ``tests/browser``, which drives the real page.
"""

import asyncio
import itertools
import json
import threading
import time

import pytest
import yaml
from trame.app import get_server
from trame_server.protocol import CoreServer

from aquakin_ui import forms
from aquakin_ui.app import Editor
from aquakin_ui.checks import CHECK_DELAY
from aquakin_ui.icons import COLOURS, OTHER_COLOUR, SVG, category_colour

from .conftest import PROJECTS
from .inprocess import InProcessWorker
from .waiting import until

BSM1 = PROJECTS / "bsm1" / "flowsheet.yaml"
_names = itertools.count()


@pytest.fixture
def make_editor():
    """``make_editor(path=None) -> (editor, worker)`` on a server of its own, with
    an :class:`InProcessWorker` that records every request."""

    def make(path=None):
        server = get_server(name=f"aquakin-ui-sync-{next(_names)}", client_type="vue3")
        worker = InProcessWorker()
        return Editor(server, worker=worker, path=path), worker

    return make


# -- aquakin's checks run in the background ---------------------------------


def test_checks_wait_for_quiet_then_run_once_off_the_loop(make_editor):
    """Two edits in quick succession give one round of checks, after
    ``CHECK_DELAY``; ``checking`` shows meanwhile and ``checked`` (the page's
    licence to say "None") is set only when the round finished.

    The quiet spell is checked from when each unit check was asked, not by
    sleeping part of it and seeing nothing yet, which a slow runner could fail.
    """
    ed, worker = make_editor(BSM1)
    n_units = len(ed.doc.units)
    threads, asked_at = [], []
    ask = ed._ask_unit

    def recording_ask(*a):
        threads.append(threading.current_thread())
        asked_at.append(time.monotonic())
        return ask(*a)

    ed._ask_unit = recording_ask

    async def go():
        assert not ed.state.checked and not ed.state.checking
        ed.schedule_checks()
        ed.schedule_checks()  # a second edit within the quiet spell
        last_edit = time.monotonic()
        assert ed.state.checking and not ed.state.checked
        await until(lambda: not ed.state.checking)
        return last_edit

    last_edit = asyncio.run(go())
    assert ed.state.checked
    # asyncio may wake a timer up to the clock's resolution early.
    resolution = time.get_clock_info("monotonic").resolution
    assert min(asked_at) >= last_edit + CHECK_DELAY - resolution
    assert worker.count("check_unit") == n_units and worker.count("check_spec") == 1
    assert threading.main_thread() not in threads and len(threads) == n_units
    assert ed.state.errors == [] and ed.state.n_recycles == 2


def test_the_redraw_after_the_checks_keeps_unapplied_edits_marked(make_editor):
    """Edits typed while a round of checks runs are still unapplied after its
    redraw (``sel_dirty``), so the next selection carries them; the browser test
    of the same name shows them applied."""
    ed, _ = make_editor(BSM1)
    ed.on_select({"nodes": ["tank1"], "edges": []})

    async def go():
        ed.schedule_checks()
        ed.state.sel_dirty = True  # the page marks a typed edit
        await until(lambda: not ed.state.checking)

    asyncio.run(go())
    assert ed.state.checked and ed.state.sel_dirty


def test_a_unit_error_is_published_and_skips_the_plant_check(make_editor):
    """A unit that does not build is shown on its node and in the list, and the
    plant is not checked until every unit builds."""
    ed, worker = make_editor(BSM1)

    async def go():
        ed.on_dropped({"kind": "cstr", "position": {"x": 0, "y": 600}})  # no volume
        await until(lambda: ed.state.checked and not ed.state.checking)

    asyncio.run(go())
    uid = ed.state.selected
    assert ed.state.errors == [f"{uid}: 'volume' is required", f"{uid}.in is not fed"]
    node = next(n for n in ed.state.nodes if n["id"] == uid)
    assert node["data"]["error"] == "'volume' is required"
    assert worker.count("check_spec") == 0


def test_the_forms_status_is_the_check_of_the_units_current_settings(make_editor):
    """The unit form shows aquakin's verdict on the settings it holds: "checking"
    until their check has finished, never the error an earlier check gave for
    settings since applied (it stood until the next round, then the line
    vanished under the user's pointer)."""
    ed, _ = make_editor()

    async def go():
        ed.on_dropped({"kind": "cstr", "position": {"x": 0, "y": 0}})  # no volume
        assert (ed.state.sel_check, ed.state.sel_error) == ("checking", None)
        await until(lambda: ed.state.checked and not ed.state.checking)
        assert (ed.state.sel_check, ed.state.sel_error) == ("error", "'volume' is required")
        ed.apply_properties(_with(ed.state.sel_rows, "volume", "1000"))
        assert (ed.state.sel_check, ed.state.sel_error) == ("checking", None)
        await until(lambda: ed.state.sel_check != "checking")
        assert (ed.state.sel_check, ed.state.sel_error) == ("ok", None)

    asyncio.run(go())


def test_each_check_is_cached_by_the_units_spec(make_editor):
    """A unit is checked again only when its settings change, and the plant only
    when the spec does; the other units' answers stand."""
    ed, worker = make_editor(BSM1)
    for uid in ed.doc.units:
        ed._check_unit(uid)
    ed._check_plant()
    assert worker.count("check_unit") == len(ed.doc.units)
    for uid in ed.doc.units:
        assert ed._check_unit(uid) is None
    assert ed._check_plant()["ok"] and worker.count("check_spec") == 1
    assert worker.count("check_unit") == len(ed.doc.units)

    ed.state.selected = "tank1"
    ed.refresh_selection()
    ed.apply_properties(_with(ed.state.sel_rows, "volume", "1200"))
    for uid in ed.doc.units:
        ed._check_unit(uid)
    ed._check_plant()
    assert worker.count("check_unit") == len(ed.doc.units) + 1
    assert (
        worker.sent[-2][1]["name"] == "tank1" and worker.sent[-2][1]["settings"]["volume"] == 1200
    )
    assert worker.count("check_spec") == 2


def test_a_background_round_asks_only_for_what_changed(make_editor):
    """The background round uses the same caches: a second round with nothing
    edited sends the worker nothing, and after one unit's edit only that unit
    and the plant are asked again."""
    ed, worker = make_editor(BSM1)
    n_units = len(ed.doc.units)

    async def round_of_checks():
        ed.schedule_checks()
        await until(lambda: not ed.state.checking)

    asyncio.run(round_of_checks())
    assert worker.count("check_unit") == n_units and worker.count("check_spec") == 1
    asyncio.run(round_of_checks())
    assert worker.count("check_unit") == n_units and worker.count("check_spec") == 1

    ed.state.selected = "tank1"
    ed.refresh_selection()
    ed.apply_properties(_with(ed.state.sel_rows, "volume", "1200"))
    asyncio.run(round_of_checks())
    assert worker.count("check_unit") == n_units + 1 and worker.count("check_spec") == 2
    asked = [f["name"] for c, f in worker.sent if c == "check_unit"]
    assert asked[-1] == "tank1"
    assert ed.state.errors == [] and ed.state.checked


def test_a_move_republishes_without_a_check(make_editor):
    ed, worker = make_editor(BSM1)

    async def go():
        ed.on_move([{"id": "tank1", "position": {"x": 11.0, "y": 22.0}}])
        assert not ed.state.checking and ed._check_task is None

    asyncio.run(go())
    tank1 = next(n for n in ed.state.nodes if n["id"] == "tank1")
    assert tank1["position"] == {"x": 11.0, "y": 22.0}
    assert worker.count("check_unit") == 0 and worker.count("check_spec") == 0


def test_a_move_of_a_unit_python_no_longer_has_is_ignored(make_editor):
    ed, _ = make_editor(BSM1)
    before = {uid: u.position for uid, u in ed.doc.units.items()}
    ed.on_move([{"id": "gone", "position": {"x": 1.0, "y": 2.0}}])
    assert {uid: u.position for uid, u in ed.doc.units.items()} == before
    assert "gone" not in ed.doc.units


# -- Open and Save run off the page's thread ---------------------------------


def test_save_runs_off_the_page_and_keeps_an_edit_made_meanwhile(make_editor, tmp_path):
    """``busy`` is set while the worker writes; an edit made meanwhile is kept
    (not replaced by what was written) and stays unsaved."""
    ed, worker = make_editor(BSM1)
    target = tmp_path / "copy.yaml"
    ed.state.spec_path = str(target)

    async def go():
        ed.save()
        assert ed.state.busy
        ed.on_move([{"id": "tank1", "position": {"x": 5.0, "y": 7.0}}])
        await until(lambda: not ed.state.busy)

    asyncio.run(go())
    assert ed.state.message == f"saved {target}"
    assert ed.doc.units["tank1"].position == {"x": 5.0, "y": 7.0}
    written = yaml.safe_load(target.read_text())
    assert written["layout"]["tank1"] != [5.0, 7.0]  # written before the move
    assert ed._unsaved()


def test_a_save_the_worker_refuses_is_reported_and_frees_the_buttons(make_editor, tmp_path):
    ed, worker = make_editor(BSM1)
    worker.refuse["write_spec"] = "the disk is full"
    target = tmp_path / "copy.yaml"
    ed.state.spec_path = str(target)

    async def go():
        ed.save()
        await until(lambda: not ed.state.busy)

    asyncio.run(go())
    assert ed.state.message == f"could not save {target}: the disk is full"
    assert not target.exists()


def test_a_flowsheet_that_cannot_be_read_leaves_the_editor_empty(make_editor, tmp_path):
    """``aquakin-ui missing.yaml`` starts with an empty flowsheet and says why."""
    missing = tmp_path / "missing.yaml"
    ed, _ = make_editor(missing)
    assert ed.doc.units == {} and ed.state.nodes == []
    assert ed.state.message.startswith(f"could not open {missing}: ")
    assert "No such file" in ed.state.message or "does not exist" in ed.state.message
    assert "Error:" not in ed.state.message  # no exception class in front


# -- what the page is sent -------------------------------------------------------


def test_the_spec_text_is_sent_only_while_the_spec_tab_is_open(make_editor):
    ed, _ = make_editor(BSM1)
    ed.state.ready()
    ed.on_move([{"id": "tank1", "position": {"x": 3.0, "y": 4.0}}])
    assert ed.state.spec_text == ""
    ed.state.panel = "spec"
    ed.state.flush()
    shown = yaml.safe_load(ed.state.spec_text)
    assert shown["layout"]["tank1"] == [3.0, 4.0]
    assert set(shown["units"]) == set(ed.doc.units)
    ed.on_move([{"id": "tank1", "position": {"x": 8.0, "y": 9.0}}])
    assert yaml.safe_load(ed.state.spec_text)["layout"]["tank1"] == [8.0, 9.0]



def test_the_spec_text_is_what_save_writes_in_yaml_1_2(make_editor):
    """The Spec tab shows aquakin's own writing of the spec: a name YAML 1.2
    would read as a number (``1e5``) quoted, one only YAML 1.1 misread
    (``NO``) bare-safe, and both read back as the text they are."""
    from aquakin.utils.yaml_text import dump_yaml, load_yaml

    ed, worker = make_editor(BSM1)
    ed.state.ready()
    ed.doc.meta["name"] = "1e5"
    ed.doc.meta["streams"] = {**ed.doc.meta.get("streams", {}), "NO": "tank1.out"}
    ed.state.panel = "spec"
    ed.state.flush()
    text = ed.state.spec_text
    assert text == dump_yaml(ed.doc.to_spec())
    assert "name: '1e5'" in text
    shown = load_yaml(text)
    assert shown["name"] == "1e5" and shown["streams"]["NO"] == "tank1.out"
    assert yaml.safe_load(text)["streams"]["NO"] == "tank1.out"
    assert worker.count("spec_text") == 1


def test_the_spec_text_is_asked_off_the_loop_and_the_latest_edit_wins(make_editor):
    """With a page served, the worker is asked from the executor; a second edit
    before the first answer cancels it, so the tab ends on the second."""
    ed, worker = make_editor(BSM1)
    ed.state.ready()
    threads = []
    ask = ed._spec_text

    def recording_ask(spec):
        threads.append(threading.current_thread())
        return ask(spec)

    ed._spec_text = recording_ask

    ed.state.panel = "spec"
    ed.state.flush()  # no page served yet: asked here and now
    opened = ed.state.spec_text
    assert worker.count("spec_text") == 1 and threads == [threading.main_thread()]

    async def go():
        ed.on_move([{"id": "tank1", "position": {"x": 3.0, "y": 4.0}}])
        ed.on_move([{"id": "tank1", "position": {"x": 8.0, "y": 9.0}}])
        assert ed.state.spec_text == opened  # not asked on the page's thread
        await until(lambda: ed.state.spec_text != opened)

    asyncio.run(go())
    assert yaml.safe_load(ed.state.spec_text)["layout"]["tank1"] == [8.0, 9.0]
    assert worker.count("spec_text") == 2  # the first move's request was cancelled
    assert threading.main_thread() not in threads[1:]


def test_a_spec_the_worker_cannot_write_says_so_in_the_tab(make_editor):
    ed, worker = make_editor(BSM1)
    ed.state.ready()
    worker.refuse["spec_text"] = "no spec today"
    ed.state.panel = "spec"
    ed.state.flush()
    assert ed.state.spec_text == "# The spec could not be written: no spec today"

def test_opening_the_studies_tab_lists_the_studies(make_editor):
    ed, worker = make_editor(BSM1)
    ed.state.ready()
    before = worker.count("list_studies")
    ed.state.panel = "studies"
    ed.state.flush()
    assert worker.count("list_studies") == before + 1
    assert worker.sent[-1][1] == {"project": str(BSM1.parent)}


def test_icons_are_sent_once_and_nodes_name_them(make_editor):
    ed, _ = make_editor(BSM1)
    assert ed.state.icons == SVG
    assert all(n["data"]["icon"] in SVG for n in ed.state.nodes)
    assert "<svg" not in json.dumps(ed.state.nodes)


def test_a_node_summarizes_its_main_settings(make_editor):
    """The node's reminder line: required numbers, then the aeration (kLa or a
    DO set-point), at most three parts."""
    ed, _ = make_editor(BSM1)
    ed.on_dropped({"kind": "cstr", "position": {"x": 0, "y": 600}})
    uid = ed.state.selected
    ed.doc.apply(uid, {**ed.doc.units[uid].settings, "volume": 1500.0}, None)
    ed.publish(checks=False)
    assert _node(ed, uid)["data"]["summary"] == "volume 1500"
    aeration = {"do_setpoint": 2.0, "species": "SO"}
    ed.doc.apply(uid, {**ed.doc.units[uid].settings, "aeration": aeration}, None)
    ed.publish(checks=False)
    assert _node(ed, uid)["data"]["summary"] == "volume 1500 · DO 2"
    aeration = {"kla": 240.0, "species": "SO"}
    ed.doc.apply(uid, {**ed.doc.units[uid].settings, "aeration": aeration}, None)
    ed.publish(checks=False)
    assert _node(ed, uid)["data"]["summary"] == "volume 1500 · kLa 240"


def test_a_splitters_summary_names_its_constant_pumps_only(make_editor):
    """A setpoint splitter's reminder lists its pump flows; a flow written as an
    expression of time has no one number to show, so it is left out."""
    ed, _ = make_editor(BSM1)
    settings = ed.doc.units["tank5_split"].settings
    port, flow = next(iter(settings["output_port_flows"].items()))
    assert _node(ed, "tank5_split")["data"]["summary"] == f"{port} {flow:g}"
    flows = {port: f"{flow:g} + 100*sin(2*pi*t)"}
    ed.doc.apply("tank5_split", {**settings, "output_port_flows": flows}, None)
    ed.publish(checks=False)
    assert _node(ed, "tank5_split")["data"]["summary"] == ""


def test_the_palette_marks_kinds_the_form_cannot_finish(make_editor):
    ed, _ = make_editor()
    marked = {k["kind"] for cat in ed.state.palette for k in cat["kinds"] if k["python"]}
    assert marked == set()  # a reagent and an SBR's phases have forms of their own


def test_a_new_flowsheet_runs_on_days(make_editor):
    ed, _ = make_editor()
    ed.on_dropped({"kind": "cstr", "position": {"x": 0, "y": 0}})
    assert ed.doc.to_spec()["options"] == {"time_unit": "d"}


# -- the unit form ---------------------------------------------------------------


def test_selecting_one_unit_opens_its_form_and_several_select_none(make_editor):
    ed, _ = make_editor(BSM1)
    ed.state.panel = "studies"
    ed.on_select({"nodes": ["tank1", "tank2"], "edges": []})
    assert ed.state.selected is None and ed.state.panel == "studies"
    assert ed.state.sel_rows == []
    ed.on_select({"nodes": ["tank1"], "edges": []})
    assert ed.state.selected == "tank1" and ed.state.panel == "properties"
    assert ed.state.sel_kind == "CSTR"
    assert _with(ed.state.sel_rows, "volume", None) is not None


def test_the_selected_units_header_takes_its_categorys_colour(make_editor):
    """The form's header is tinted like the unit's card: its category's colour."""
    ed, _ = make_editor(BSM1)
    ed.on_select({"nodes": ["tank1"], "edges": []})
    assert ed.state.sel_colour == COLOURS["reactor"]
    ed.on_select({"nodes": ["clarifier"], "edges": []})
    assert ed.state.sel_colour == COLOURS["separator"]


def test_a_category_without_a_colour_of_its_own_is_grey():
    assert category_colour("no-such-category") == OTHER_COLOUR
    assert OTHER_COLOUR not in COLOURS.values()


def test_a_refused_selection_is_sent_back_to_the_canvas(make_editor):
    """When the form's edits cannot be read, Python keeps their unit selected
    and sends the canvas nodes marking it, each time a list that differs from
    the last one sent (trame sends nothing for an unchanged value)."""
    ed, _ = make_editor(BSM1)
    ed.on_select({"nodes": ["tank1"], "edges": []})
    rows = _with(ed.state.sel_rows, "volume", "lots")
    ed.on_select({"nodes": ["tank2"], "edges": []}, pending=rows)
    first = ed.state.nodes
    assert ed.state.selected == "tank1"
    assert [n["id"] for n in first if n["selected"]] == ["tank1"]
    ed.on_select({"nodes": ["tank3"], "edges": []}, pending=rows)
    second = ed.state.nodes
    assert [n["id"] for n in second if n["selected"]] == ["tank1"]
    assert second != first
    assert [n for n in second if n["id"] != "tank1"] == [n for n in first if n["id"] != "tank1"]
    ed.publish(checks=False)  # an ordinary redraw carries no revision
    assert all("revision" not in n for n in ed.state.nodes)


def test_selection_is_marked_by_python(make_editor):
    ed, _ = make_editor(BSM1)
    ed.on_select({"nodes": ["tank2"], "edges": []})
    ed.publish(checks=False)
    assert [n["id"] for n in ed.state.nodes if n["selected"]] == ["tank2"]


def test_a_reset_form_carries_a_new_revision_and_clears_dirty(make_editor):
    """``cancel_apply`` marks the first row with a new revision each time (so
    the page drops the declined edits), and only the first row."""
    ed, _ = make_editor(BSM1)
    ed.on_select({"nodes": ["tank1"], "edges": []})
    plain = forms.rows_for(ed.doc, "tank1", ed.model_info)
    ed.state.sel_dirty = True
    ed.cancel_apply()
    first = ed.state.sel_rows
    assert first[0] == {**plain[0], "revision": 1} and first[1:] == plain[1:]
    assert not ed.state.sel_dirty
    ed.cancel_apply()
    assert ed.state.sel_rows[0]["revision"] == 2


def test_a_reset_with_nothing_selected_sends_no_rows(make_editor):
    ed, _ = make_editor(BSM1)
    ed.cancel_apply()
    assert ed.state.sel_rows == [] and not ed.state.confirm_open


def test_confirming_with_nothing_pending_changes_nothing(make_editor):
    ed, _ = make_editor(BSM1)
    ed.on_select({"nodes": ["tank1"], "edges": []})
    before = ed.doc.snapshot()
    ed.confirm_apply()
    assert ed.doc.snapshot() == before and not ed.state.can_undo


def test_a_model_change_that_cannot_be_read_changes_nothing(make_editor):
    """``reshape_form`` with an unreadable field elsewhere in the form keeps the
    unit as it was and names the field."""
    ed, _ = make_editor(BSM1)
    ed.on_select({"nodes": ["tank1"], "edges": []})
    before = ed.doc.snapshot()
    rows = _with(ed.state.sel_rows, "volume", "lots", copy=True)
    i = next(i for i, r in enumerate(rows) if r["key"] == "model")
    ed.reshape_form(rows, i, "asm3")
    assert ed.doc.snapshot() == before
    assert set(ed.state.sel_errors) == {"volume"}


def test_a_model_change_that_cannot_be_read_draws_the_page_rows_again(make_editor):
    """The page marks the choice's row waiting and takes no input until rows
    come back; a choice that cannot be applied sends back the page's own rows,
    the unapplied edit kept and the mark gone."""
    ed, _ = make_editor(BSM1)
    ed.on_select({"nodes": ["tank1"], "edges": []})
    rows = _with(ed.state.sel_rows, "volume", "lots")
    i = next(i for i, r in enumerate(rows) if r["key"] == "model")
    rows[i]["waiting"] = True
    ed.reshape_form(rows, i, "asm3")
    assert _with(ed.state.sel_rows, "volume", None)["value"] == "lots"
    assert _with(ed.state.sel_rows, "model", None)["value"] == rows[i]["value"]
    assert not any("waiting" in r for r in ed.state.sel_rows)


def test_removing_a_unit_keeps_another_selection(make_editor):
    ed, _ = make_editor(BSM1)
    ed.on_select({"nodes": ["tank1"], "edges": []})
    ed.on_remove({"nodes": ["tank5"], "edges": []})
    assert ed.state.selected == "tank1" and "tank5" not in ed.doc.units
    ed.on_remove({"nodes": ["tank1"], "edges": []})
    assert ed.state.selected is None


def test_a_model_the_worker_cannot_describe_is_asked_once(make_editor):
    """A model the worker refuses has no description (no condition or species
    rows); a dropped unit still gets the model, and the refusal is remembered."""
    ed, worker = make_editor()
    worker.refuse["model"] = "no such model"
    assert ed.model_info("asm1") is None
    assert ed.model_info("asm1") is None
    assert worker.count("model") == 1
    ed.on_dropped({"kind": "cstr", "position": {"x": 0, "y": 0}})
    assert ed.doc.units[ed.state.selected].settings == {"model": "asm1"}


def test_a_kind_without_a_model_is_dropped_with_no_settings(make_editor):
    """A dosing unit has no model setting: nothing is filled in, nothing asked."""
    ed, worker = make_editor()
    ed.on_dropped({"kind": "dosing", "position": {"x": 0, "y": 0}})
    assert ed.doc.units[ed.state.selected].settings == {}
    assert worker.count("model") == 0


def test_a_reagent_set_in_the_form_builds_and_survives_save_and_open(make_editor, tmp_path):
    """Choosing the reagent's model redraws the composition with its species;
    the reagent composed there builds, and Save then Open give it back."""
    from aquakin.plant.catalog import model_info

    ed, _ = make_editor()
    ed.on_dropped({"kind": "dosing", "position": {"x": 0, "y": 0}})
    uid = ed.state.selected
    assert ed._check_unit(uid) == "'reagent' is required"
    rows = ed.state.sel_rows
    ed.reshape_form(rows, next(i for i, r in enumerate(rows) if r["key"] == "reagent.model"), "asm3")
    composition = _with(ed.state.sel_rows, "reagent.composition", None)
    assert composition["items"] == [s["name"] for s in model_info("asm3")["species"]]
    entries = [{"species": "SS", "value": "250000"}]
    rows = _with(_with(ed.state.sel_rows, "reagent.composition", entries), "flow", "3")
    assert ed.apply_properties(rows)
    reagent = {"model": "asm3", "composition": {"SS": 250000.0}}
    assert ed.doc.units[uid].settings == {"flow": 3.0, "reagent": reagent}
    assert ed._check_unit(uid) is None

    ed.state.spec_path = str(tmp_path / "flowsheet.yaml")
    ed.save()
    ed.open(tmp_path / "flowsheet.yaml")
    assert ed.doc.units[uid].settings["reagent"] == reagent
    assert yaml.safe_load((tmp_path / "flowsheet.yaml").read_text())["units"][uid]["reagent"] == (
        reagent
    )


def test_an_sbr_set_up_in_the_form_builds_and_survives_save_and_open(make_editor, tmp_path):
    """Choosing a settling kind redraws its arguments; phases typed into the
    table and that settling model build the SBR, and Save then Open give them back."""
    ed, _ = make_editor()
    ed.on_dropped({"kind": "sbr", "position": {"x": 0, "y": 0}})
    uid = ed.state.selected
    assert ed._check_unit(uid) == "'phases' is required"
    rows = ed.state.sel_rows
    assert _with(rows, "feed_flow", None) is None  # no fill pump until a mode says so
    ed.reshape_form(rows, next(i for i, r in enumerate(rows) if r["key"] == "feed"), "storage")
    assert _with(ed.state.sel_rows, "storage_volume", None) is not None
    assert _node(ed, uid)["data"]["outputs"] == ["effluent", "overflow"]
    rows = ed.state.sel_rows
    ed.reshape_form(rows, next(i for i, r in enumerate(rows) if r["key"] == "feed"), "batch")
    assert _with(ed.state.sel_rows, "storage_volume", None) is None
    assert _node(ed, uid)["data"]["outputs"] == ["effluent"]
    rows = ed.state.sel_rows
    ed.reshape_form(rows, next(i for i, r in enumerate(rows) if r["key"] == "settling.kind"), "layered")
    assert _with(ed.state.sel_rows, "settling.n_layers", None)["placeholder"] == "4 (default)"
    phases = _with(ed.state.sel_rows, "phases", None)
    fill = {**phases["blank"], "name": "fill", "duration": "0.1", "feed": True}
    decant = {**phases["blank"], "name": "decant", "duration": "0.1", "decant": True}
    rows = ed.state.sel_rows
    for key, value in {
        "phases": [fill, decant],
        "settling.n_layers": "3",
        "full_volume": "100",
        "feed_flow": "1",
        "decant_flow": "1",
    }.items():
        rows = _with(rows, key, value)
    assert ed.apply_properties(rows)
    settings = ed.doc.units[uid].settings
    assert [p["name"] for p in settings["phases"]] == ["fill", "decant"]
    assert settings["settling"] == {"kind": "layered", "n_layers": 3}
    assert ed._check_unit(uid) is None

    ed.state.spec_path = str(tmp_path / "flowsheet.yaml")
    ed.save()
    ed.open(tmp_path / "flowsheet.yaml")
    written = yaml.safe_load((tmp_path / "flowsheet.yaml").read_text())["units"][uid]
    assert (written["feed"], written["feed_flow"], written["storage_volume"]) == ("batch", 1.0, None)
    # Saved with every field, the kla left empty at its default included.
    assert ed.doc.units[uid].settings["phases"] == written["phases"]
    assert written["phases"] == [{**p, "kla": 0.0} for p in settings["phases"]]
    assert written["settling"] == {
        "kind": "layered",
        "n_layers": 3,
        "v_settle": 100.0,
        "area": 1.0,
        "remix_rate": 1000.0,
    }


def _node(ed, uid):
    return next(n for n in ed.state.nodes if n["id"] == uid)


def _waiting(rows):
    """``rows`` as the page sends them from Apply: the first marked waiting."""
    return [{**rows[0], "waiting": True}, *(dict(r) for r in rows[1:])]


def _drawn(ed):
    """Whether the form is drawn without a waiting mark, the first row carrying
    a revision: rows the page takes over whatever it holds."""
    rows = ed.state.sel_rows
    return "revision" in rows[0] and not any(r.get("waiting") for r in rows)


def test_apply_draws_the_applied_form_over_the_page_rows(make_editor):
    """The page marks a row waiting when Apply is pressed and takes no input
    until rows come back; an applied form comes back as the document has it,
    marked so the page takes it, and no longer unapplied."""
    ed, _ = make_editor(BSM1)
    ed.on_select({"nodes": ["tank1"], "edges": []})
    ed.state.sel_dirty = True
    ed.apply_form(_waiting(_with(ed.state.sel_rows, "volume", "1200")))
    assert ed.doc.units["tank1"].settings["volume"] == 1200
    assert _drawn(ed) and _with(ed.state.sel_rows, "volume", None)["value"] == "1200"
    assert not ed.state.sel_dirty and ed.state.sel_errors == {}


@pytest.mark.parametrize("action", ["apply", "select another unit"])
def test_the_page_is_sent_the_form_applied_whatever_python_last_heard(make_editor, action):
    """The page sends a request at once but queues its mark of a typed edit
    (``sel_dirty``) behind Python's answers to its earlier messages, so Python
    can apply or redraw the form before it hears the mark, still holding
    ``False``. ``False`` is sent all the same; trame alone would send nothing,
    it being the value last pushed, and the page would keep "Apply changes"."""
    ed, _ = make_editor(BSM1)
    ed.on_select({"nodes": ["tank1"], "edges": []})
    ed.state.ready()
    ed.state.flush()
    sent = []
    ed.state.change("sel_dirty")(lambda sel_dirty, **_: sent.append(sel_dirty))
    assert ed.state.sel_dirty is False  # the page's mark has not arrived
    if action == "apply":
        ed.apply_form(_waiting(_with(ed.state.sel_rows, "volume", "1200")))
    else:
        ed.on_select({"nodes": ["tank2"], "edges": []})
    ed.state.flush()
    assert sent and sent[-1] is False


@pytest.mark.parametrize("action", ["apply", "select another unit"])
def test_the_form_and_its_mark_are_one_message(make_editor, action):
    """An edit made between a message with the form's rows and one with the mark
    that it has no edits would be marked as none, and lost (#2217). The mark is
    sent though Python, which has not heard of the page's edit, holds it."""
    ed, _ = make_editor(BSM1)
    protocol = CoreServer.__new__(CoreServer)  # trame's own choice of what to send, no socket
    protocol._clients_state, sent = {}, []
    protocol.publish = lambda topic, state, **_: sent.append(state)
    ed.server._root_protocol = protocol
    ed.on_select({"nodes": ["tank1"], "edges": []})
    ed.state.ready()
    ed.state.flush()
    sent.clear()
    with ed.state:  # as trame runs a page event
        if action == "apply":
            ed.apply_form(_waiting(_with(ed.state.sel_rows, "volume", "1200")))
        else:
            ed.on_select({"nodes": ["tank2"], "edges": []})
    of_the_form = [m for m in sent if m.keys() & {"sel_rows", "sel_dirty", "selected"}]
    assert len(of_the_form) == 1
    assert of_the_form[0]["sel_dirty"] is False and of_the_form[0]["sel_rows"] == ed.state.sel_rows


def test_apply_works_where_trame_refuses_to_forget_a_value_twice(make_editor):
    """Apply clears the mark as it redraws the form and again as it resets it.
    trame-server before 4.1 raises ``KeyError`` at the second."""

    class Protocol:
        def __init__(self):
            self.pushed, self.sent = {}, []

        def push_state_change(self, state):
            self.sent.append(dict(state))
            self.pushed.update(state)

        def clear_state_client_cache(self, *names):
            for name in names:
                del self.pushed[name]

    ed, _ = make_editor(BSM1)
    protocol = ed.server._root_protocol = Protocol()
    ed.state.ready()
    ed.state.flush()
    with ed.state:
        ed.on_select({"nodes": ["tank1"], "edges": []})
    protocol.sent.clear()
    with ed.state:
        ed.apply_form(_waiting(_with(ed.state.sel_rows, "volume", "1200")))
    assert ed.doc.units["tank1"].settings["volume"] == 1200
    assert [m["sel_dirty"] for m in protocol.sent if "sel_dirty" in m] == [False]


def test_apply_with_nothing_changed_still_draws_the_form(make_editor):
    """An Apply that changes nothing redraws no rows from the document, and
    rows come back all the same, or the page would wait for them for good."""
    ed, _ = make_editor(BSM1)
    ed.on_select({"nodes": ["tank1"], "edges": []})
    before = ed.doc.snapshot()
    ed.state.sel_dirty = True
    ed.apply_form(_waiting(ed.state.sel_rows))
    assert ed.doc.snapshot() == before
    assert _drawn(ed) and not ed.state.sel_dirty


def test_an_apply_that_cannot_be_read_draws_the_page_rows_again(make_editor):
    """An unreadable field leaves the unit as it was; the page's own rows come
    back, the edit kept, still unapplied, and the field named."""
    ed, _ = make_editor(BSM1)
    ed.on_select({"nodes": ["tank1"], "edges": []})
    before = ed.doc.snapshot()
    ed.state.sel_dirty = True
    ed.apply_form(_waiting(_with(ed.state.sel_rows, "volume", "lots")))
    assert ed.doc.snapshot() == before
    assert _drawn(ed) and _with(ed.state.sel_rows, "volume", None)["value"] == "lots"
    assert ed.state.sel_dirty and set(ed.state.sel_errors) == {"volume"}


def test_an_apply_awaiting_confirmation_draws_the_page_rows_again(make_editor):
    """Settings that remove a wired port wait for the user's confirmation, and
    the page's rows come back meanwhile."""
    ed, _ = make_editor(BSM1)
    ed.on_select({"nodes": ["tank1"], "edges": []})
    before = ed.doc.snapshot()
    ed.apply_form(_waiting(_with(ed.state.sel_rows, "input_port_names", "a")))
    assert ed.state.confirm_open and ed.doc.snapshot() == before
    assert _drawn(ed) and _with(ed.state.sel_rows, "input_port_names", None)["value"] == "a"


def test_a_move_keeps_the_form_edits_unapplied(make_editor):
    """A unit moved while the form holds unapplied edits redraws the flowsheet;
    the edits stay marked unapplied, so the next selection still applies them."""
    ed, _ = make_editor(BSM1)
    ed.on_select({"nodes": ["tank1"], "edges": []})
    ed.state.sel_dirty = True  # the page marks a typed edit
    ed.on_move([{"id": "tank2", "position": {"x": 11.0, "y": 22.0}}])
    assert ed.state.sel_dirty


def test_a_redraw_keeps_the_page_rows_sent_back_with_their_mark(make_editor):
    """Rows sent back unapplied carry a revision mark, so they never equal the
    document's; a later redraw of the flowsheet (a round of checks ending, a
    move) still leaves the page's rows and their unapplied mark alone while the
    unit's settings are unchanged, and draws them again once they change."""
    ed, _ = make_editor(BSM1)
    ed.on_select({"nodes": ["tank1"], "edges": []})
    rows = _with(ed.state.sel_rows, "volume", "lots")
    i = next(i for i, r in enumerate(rows) if r["key"] == "model")
    ed.reshape_form(rows, i, "asm3")
    ed.state.sel_dirty = True
    ed.publish(checks=False)
    assert _with(ed.state.sel_rows, "volume", None)["value"] == "lots"
    assert ed.state.sel_dirty and set(ed.state.sel_errors) == {"volume"}
    ed.cancel_apply()  # the user keeps the unit as it was
    assert _with(ed.state.sel_rows, "volume", None)["value"] == "1000"
    assert not ed.state.sel_dirty and ed.state.sel_errors == {}


def _with(rows, key, value, copy=False):
    """``rows`` with ``key``'s value set (a copy when ``copy``); with ``value``
    ``None``, the row itself (``None`` when absent)."""
    if value is None:
        return next((r for r in rows if r["key"] == key), None)
    return [{**r, "value": value} if r["key"] == key else dict(r) for r in rows]


def test_the_clock_changes_only_on_an_empty_flowsheet(make_editor):
    """Changing the plant's clock would read every flow, rate and time already
    set per the new clock: on BSM1 it is refused and nothing changes (a
    splitter's pump flow keeps its value and its per-day label); a new
    flowsheet takes it, and its first unit is then on hours."""
    ed, _ = make_editor(BSM1)
    settings = ed.doc.units["tank5_split"].settings
    flows = dict(settings["output_port_flows"])
    ed.set_plant_option("time_unit", "h")
    assert ed.state.plant_errors["time_unit"] == [
        "the clock can be changed only on an empty flowsheet: every flow, rate and time "
        "already set is read per 'd', and would be read per 'h' unchanged. Start a new "
        "flowsheet on the clock you want"
    ]
    assert ed.doc.options.get("time_unit", "d") == "d" and not ed.state.can_undo
    assert ed.doc.units["tank5_split"].settings["output_port_flows"] == flows
    ed.set_plant_option("time_unit", "d")  # the clock it has: no edit, no error
    assert "time_unit" not in ed.state.plant_errors and not ed.state.can_undo

    ed, _ = make_editor()
    ed.set_plant_option("time_unit", "h")
    assert ed.state.plant_errors == {} and ed.doc.options["time_unit"] == "h"
    ed.on_dropped({"kind": "cstr", "position": {"x": 0, "y": 0}})
    assert ed.doc.to_spec()["options"] == {"time_unit": "h"}
