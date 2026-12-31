"""The canvas's sync rules (``.claude/rules/ui.md``), observed in the page.

The header chip counts Python's document ("10 units · 11 connections"), so
what Python holds is read there, and what the canvas draws from its elements.
"""

import re

import pytest

from .conftest import checks_done, messages, python_answered, record_messages

sync_api = pytest.importorskip("playwright.sync_api")
expect = sync_api.expect

NODE = ".vue-flow__node"
EDGE = ".vue-flow__edge"


def _counts(page, units, connections):
    expect(
        page.get_by_text(re.compile(rf"^{units} units · {connections} connections"))
    ).to_be_visible()


def _undo(page):
    return page.get_by_title("Undo the last edit of the flowsheet")


def _unit(page, uid):
    return page.locator(f'{NODE}[data-id="{uid}"]')


def test_every_loaded_wire_is_drawn(page):
    """Every connection Python sends is drawn (none is dropped by validation
    meant for wires being drawn)."""
    _counts(page, 10, 11)
    expect(page.locator(NODE)).to_have_count(10)
    expect(page.locator(EDGE)).to_have_count(11)


def _handle(page, uid, port):
    return _unit(page, uid).locator(f'.vue-flow__handle[data-handleid="{port}"]')


def _draw_wire(page, source, target):
    """Drag from one handle to another, as a user draws a wire."""
    a, b = source.bounding_box(), target.bounding_box()
    page.mouse.move(a["x"] + a["width"] / 2, a["y"] + a["height"] / 2)
    page.mouse.down()
    page.mouse.move(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2, steps=12)
    page.mouse.up()


def test_a_wire_into_a_fed_input_is_refused_while_drawn(page):
    """The handles judge a wire being drawn: one into an input that is already
    fed never reaches Python (which would refuse it with a message), while a
    valid one, drawn after it, does."""
    record_messages(page)
    _unit(page, "influent").click()
    page.keyboard.press("Delete")  # frees inlet_mix.fresh
    _counts(page, 9, 10)
    _draw_wire(page, _handle(page, "clarifier", "overflow"), _handle(page, "tank2", "inlet"))
    _draw_wire(page, _handle(page, "clarifier", "overflow"), _handle(page, "inlet_mix", "fresh"))
    _counts(page, 9, 11)  # Python has handled both, in order
    assert messages(page) == ["removed influent: Undo brings it back"]


def test_pythons_updates_are_applied_as_a_diff(page):
    """A selection and a renamed unit come back from Python as new lists; the
    canvas updates its nodes in place rather than rebuilding them."""
    page.eval_on_selector_all(NODE, "els => els.forEach(e => e.dataset.kept = 'yes')")
    _unit(page, "tank1").click()
    label = page.get_by_label("Label", exact=True)
    label.fill("First tank")
    page.get_by_role("button", name="Apply").click()
    expect(_unit(page, "tank1").locator(".ak-name")).to_have_text("First tank")
    expect(page.locator(f"{NODE}[data-kept='yes']")).to_have_count(10)
    expect(page.locator(EDGE)).to_have_count(11)
    expect(_unit(page, "tank1")).to_have_class(re.compile(r"\bselected\b"))


def test_a_unit_and_its_wires_are_one_removal(page):
    """Delete removes the unit and its two wires; one Undo brings all back."""
    record_messages(page)
    _unit(page, "tank3").click()
    page.keyboard.press("Delete")
    _counts(page, 9, 9)
    expect(page.locator(EDGE)).to_have_count(9)
    assert messages(page) == ["removed tank3: Undo brings it back"]
    _undo(page).click()
    _counts(page, 10, 11)
    expect(page.locator(EDGE)).to_have_count(11)
    expect(_undo(page)).to_be_disabled()


def test_backspace_on_the_canvas_removes_the_selected_unit(page):
    """A Mac keyboard's delete key sends Backspace: on the canvas it removes
    like Delete, as one removal."""
    _unit(page, "tank3").click()
    page.keyboard.press("Backspace")
    _counts(page, 9, 9)
    expect(page.locator(NODE)).to_have_count(9)
    _undo(page).click()
    _counts(page, 10, 11)


def test_backspace_in_a_dialog_does_not_reach_the_canvas(page):
    """A unit stays selected behind a dialog; Backspace pressed there (on one
    of its buttons, not a text field) removes nothing."""
    _unit(page, "tank3").click()
    page.get_by_role("button", name="New project").click()
    create = page.locator(".v-dialog").get_by_role("button", name="Create")
    create.focus()
    page.keyboard.press("Backspace")
    page.keyboard.press("Escape")
    expect(create).to_be_hidden()
    # The unit is still there and still selected: Backspace on the canvas now
    # removes it, so nothing was removed before.
    _counts(page, 10, 11)
    _unit(page, "tank3").click()
    page.keyboard.press("Backspace")
    _counts(page, 9, 9)


def test_a_removal_python_makes_is_not_echoed_back(page):
    """Undoing a dropped unit removes it from Python's list and so from the
    canvas; the canvas does not report that removal as an edit (which would
    leave something to undo)."""
    canvas = page.locator(".vue-flow__pane")
    page.get_by_text("CSTR", exact=True).first.drag_to(canvas, target_position={"x": 300, "y": 650})
    _counts(page, 11, 11)
    _undo(page).click()
    _counts(page, 10, 11)
    expect(page.locator(NODE)).to_have_count(10)
    page.wait_for_timeout(500)
    expect(_undo(page)).to_be_disabled()


def test_the_form_reaches_python_on_apply_only(page):
    """Typing changes nothing in Python; Apply sends the whole form."""
    summary = _unit(page, "tank1").locator(".ak-summary")
    expect(summary).to_have_text("volume 1000")
    _unit(page, "tank1").click()
    page.get_by_label("volume *").fill("1500")
    page.wait_for_timeout(1000)
    expect(summary).to_have_text("volume 1000")
    expect(_undo(page)).to_be_disabled()
    page.get_by_role("button", name="Apply").click()
    expect(summary).to_have_text("volume 1500")


def test_selecting_another_unit_applies_the_forms_edits_first(page):
    """Unapplied edits travel with the next selection and are applied to the
    unit they were typed for."""
    _unit(page, "tank1").click()
    page.get_by_label("volume *").fill("1700")
    _unit(page, "tank2").click()
    expect(_unit(page, "tank1").locator(".ak-summary")).to_have_text("volume 1700")
    expect(page.get_by_label("identifier")).to_have_value("tank2")


def _answered(page):
    """Wait until Python's answer to the form has arrived: until then a row is
    marked waiting and the form takes no entries."""
    page.wait_for_function("() => !window.trame.state.get('sel_rows').some(r => r.waiting)")


def test_edits_typed_while_the_checks_run_still_travel_with_the_next_selection(page):
    """The checks an Apply starts end with a redraw of the flowsheet; edits typed
    before it are still unapplied edits after it, so the next selection applies
    them rather than dropping them."""
    _unit(page, "tank1").click()
    page.get_by_label("volume *").fill("1500")
    page.get_by_role("button", name="Apply changes").click()  # starts a round of checks
    _answered(page)
    page.get_by_role("tab", name="Unit").click()
    page.get_by_label("volume *").fill("1700")
    checks_done(page)  # the round has ended, with its redraw
    _unit(page, "tank2").click()
    expect(_unit(page, "tank1").locator(".ak-summary")).to_have_text("volume 1700")


def test_nothing_entered_while_apply_is_answered_is_lost(page, relay):
    """Python answers Apply with the form's rows, which replace the page's; an
    entry the form took before they arrived would vanish under them, and the
    next selection would not apply it. So until then the form takes none, and
    afterwards what it shows is what the next selection applies."""
    _unit(page, "tank1").click()
    volume = page.get_by_label("volume *")
    volume.fill("1500")
    relay.hold()
    page.get_by_role("button", name="Apply changes").click()
    try:  # typed as a person types: `fill` writes into a form that takes no input
        volume.click(timeout=1000)
        page.keyboard.press("ControlOrMeta+A")
        page.keyboard.type("1700")
        taken = "1700"
    except sync_api.TimeoutError:
        taken = "1500"
    relay.release()
    # Python's answer has arrived: the canvas draws the applied volume.
    expect(_unit(page, "tank1").locator(".ak-summary")).to_have_text("volume 1500")
    _answered(page)
    expect(volume).to_have_value(taken)
    volume.fill("1800")  # and the form takes entries again
    checks_done(page)
    _unit(page, "tank2").click()
    expect(_unit(page, "tank1").locator(".ak-summary")).to_have_text("volume 1800")


def test_an_applied_form_is_shown_applied_though_the_page_said_otherwise_late(page, relay):
    """The page queues its mark of a typed edit behind Python's answer to its
    earlier messages, but sends Apply at once, so the mark can reach Python
    after Apply has cleared it. Apply still shows the form applied ("Apply",
    not "Apply changes"), and the next selection carries no stale edits."""
    _unit(page, "tank1").click()
    expect(page.get_by_label("volume *")).to_have_value("1000")  # the form is drawn
    relay.hold()  # Python's answers wait, so the page's mark waits behind them
    page.get_by_label("volume *").click()
    page.keyboard.press("ControlOrMeta+A")
    page.keyboard.type("1500")
    page.get_by_role("button", name="Apply changes").click()
    relay.release()
    expect(_unit(page, "tank1").locator(".ak-summary")).to_have_text("volume 1500")
    _answered(page)
    expect(page.get_by_role("button", name="Apply", exact=True)).to_be_visible()


@pytest.mark.parametrize("bad", ["nan", "lots"])
def test_an_unreadable_edit_keeps_its_unit_and_names_the_field(page, bad):
    """Edits that cannot be read are not applied, and not dropped: the form
    stays on the unit they were typed for, with the field's error."""
    _unit(page, "tank1").click()
    page.get_by_label("volume *").fill(bad)
    _unit(page, "tank2").click()
    expect(page.get_by_text(re.compile(r"^tank1: Volume: "))).to_be_visible()
    expect(page.get_by_label("identifier")).to_have_value("tank1")
    expect(page.get_by_label("volume *")).to_have_value(bad)
    expect(_unit(page, "tank1").locator(".ak-summary")).to_have_text("volume 1000")


def test_the_first_checks_are_reported_when_they_finish(page):
    """The checks the editor starts with run while the page connects; when
    they finish, the page stops saying "checking" and says there are none."""
    checks_done(page)
    expect(page.get_by_text("aquakin is checking the flowsheet")).to_have_count(0)


def test_an_edit_made_as_the_form_appears_is_kept(page, relay):
    """A unit's form and its mark of having no edits reach the page together. In
    two messages, an edit made between them was marked as none, and lost at the
    next selection without a word (#2217)."""
    relay.hold_after(lambda state: state.get("selected") == "tank1" and "sel_rows" in state)
    _unit(page, "tank1").click()
    volume = page.get_by_label("volume *")
    expect(volume).to_have_value("1000")
    volume.fill("1234")
    relay.release()
    python_answered(page)
    expect(page.get_by_role("button", name="Apply changes")).to_be_visible()
    _unit(page, "tank2").click()
    expect(_unit(page, "tank1").locator(".ak-summary")).to_have_text("volume 1234")
    expect(page.get_by_label("identifier")).to_have_value("tank2")


def test_the_canvas_shows_the_unit_python_keeps_selected(page):
    """When the form's edits cannot be read, Python keeps their unit selected,
    and the canvas shows that unit selected rather than the one clicked."""
    _unit(page, "tank1").click()
    page.get_by_label("volume *").fill("lots")
    _unit(page, "tank2").click()
    expect(page.locator(".v-messages__message").get_by_text("not a number")).to_be_visible()
    expect(page.get_by_label("identifier")).to_have_value("tank1")
    expect(_unit(page, "tank1")).to_have_class(re.compile(r"\bselected\b"))
    expect(_unit(page, "tank2")).not_to_have_class(re.compile(r"\bselected\b"))
    # Every later click is refused the same way while the edits stand.
    _unit(page, "tank3").click()
    expect(_unit(page, "tank1")).to_have_class(re.compile(r"\bselected\b"))
    expect(_unit(page, "tank3")).not_to_have_class(re.compile(r"\bselected\b"))


def test_a_wire_python_holds_is_drawn_though_drawing_it_would_be_refused(page, tmp_path):
    """Python is the authority on loaded wires, even one the drawing check would
    refuse: a file with a second wire into a fed input, opened over the drawn
    BSM1, adds that wire to a canvas whose other wires stay, and it is drawn.
    (Vue Flow judges every edge it adds with its canvas-wide validator, against
    the edges already there, so the check placed there instead of on the
    handles drops this one; the first load, into an empty canvas, cannot tell.)"""
    spec = tmp_path / "bsm1" / "flowsheet.yaml"
    text = spec.read_text()
    fed = "- tank1.out -> tank2.inlet\n"
    assert fed in text
    two = spec.with_name("two_wires.yaml")
    two.write_text(text.replace(fed, fed + "- clarifier.overflow -> tank2.inlet\n"))
    record_messages(page)
    page.get_by_placeholder("path/to/flowsheet.yaml").fill(str(two))
    page.get_by_role("button", name="Open", exact=True).click()
    _counts(page, 10, 12)
    expect(page.locator(EDGE)).to_have_count(12)
    assert messages(page) == [f"opened {two}"]


def _zoom(page):
    """The canvas's zoom, read from its transformation pane."""
    transform = page.locator(".vue-flow__transformationpane").evaluate("el => el.style.transform")
    return float(re.search(r"scale\(([\d.]+)\)", transform).group(1))


def _drop_cstr(page, units):
    canvas = page.locator(".vue-flow__pane")
    page.get_by_text("CSTR", exact=True).first.drag_to(canvas, target_position={"x": 300, "y": 300})
    expect(page.locator(NODE)).to_have_count(units)
    # The new node is measured, so a refit it would start has happened.
    expect(page.locator(f"{NODE}.selected")).to_have_count(1)


def test_a_zoom_button_ends_the_automatic_framing(page):
    """The zoom buttons, like a wheel or a drag, leave the view where the user
    put it: dropping a unit afterwards does not frame the flowsheet again
    (which undid the button's zoom)."""
    fitted = _zoom(page)
    page.locator(".vue-flow__controls-zoomout").click()
    page.locator(".vue-flow__controls-zoomout").click()
    expect(page.locator(".vue-flow__transformationpane")).not_to_have_attribute(
        "style", re.compile(rf"scale\({fitted}\)")
    )
    zoomed = _zoom(page)
    assert zoomed < fitted
    _drop_cstr(page, 11)
    _counts(page, 11, 11)
    assert _zoom(page) == zoomed


def test_framing_a_few_units_does_not_enlarge_them(page):
    """With one unit left, framing the flowsheet keeps it at full size rather
    than zooming in as far as the canvas allows."""
    box = page.locator(".vue-flow__pane").bounding_box()
    page.keyboard.down("Shift")
    page.mouse.move(box["x"] + 2, box["y"] + 2)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] - 2, box["y"] + box["height"] - 2, steps=12)
    page.mouse.up()
    page.keyboard.up("Shift")
    page.keyboard.press("Delete")
    _counts(page, 0, 0)
    _drop_cstr(page, 1)
    _counts(page, 1, 0)
    page.locator(".vue-flow__controls-fitview").click()
    assert _zoom(page) <= 1


def test_the_palette_search_shows_only_the_units_it_matches(page):
    """Typing in the palette's search hides every unit whose name lacks the
    text, and the headings of groups left empty; clearing it shows them all."""
    items = page.locator(".ak-pal-item")
    total = items.count()
    search = page.get_by_placeholder("Find a unit")
    search.fill("clarifier")
    expect(items.filter(visible=True)).to_have_count(3)
    expect(page.locator(".ak-pal-head", has_text="Separators")).to_be_visible()
    expect(page.locator(".ak-pal-head", has_text="Reactors")).to_be_hidden()
    search.fill("")
    expect(items.filter(visible=True)).to_have_count(total)


def test_a_sensor_is_wired_to_an_outlet_that_feeds_a_unit(page, tmp_path):
    """A sensor reads a stream without taking it, so the canvas draws its wire from a
    used outlet, and a unit's wire from an outlet a sensor reads; a second unit is
    still refused. The wires are there after saving and opening the file again."""
    spec = tmp_path / "bsm1" / "flowsheet.yaml"
    sensor = "    kind: sensor\n    model: asm1\n    measured: SNH\n    tau: 0.01\n    signal_name: "
    probes = "".join(f"  {uid}:\n{sensor}{uid}_reading\n" for uid in ("probe", "final"))
    sensed = spec.with_name("sensed.yaml")
    sensed.write_text(spec.read_text().replace("\nunits:\n", f"\nunits:\n{probes}"))

    def open_file(path):
        page.get_by_placeholder("path/to/flowsheet.yaml").fill(str(path))
        page.get_by_role("button", name="Open", exact=True).click()

    open_file(sensed)
    _counts(page, 12, 11)
    record_messages(page)
    _unit(page, "influent").click()
    page.keyboard.press("Delete")  # frees inlet_mix.fresh
    _counts(page, 11, 10)
    _draw_wire(page, _handle(page, "tank1", "out"), _handle(page, "inlet_mix", "fresh"))  # refused
    _draw_wire(page, _handle(page, "tank1", "out"), _handle(page, "probe", "measured"))
    _counts(page, 11, 11)
    _draw_wire(page, _handle(page, "clarifier", "overflow"), _handle(page, "final", "measured"))
    _counts(page, 11, 12)
    _draw_wire(page, _handle(page, "clarifier", "overflow"), _handle(page, "inlet_mix", "fresh"))
    _counts(page, 11, 13)
    expect(page.locator(EDGE)).to_have_count(13)
    assert messages(page)[-1] == "removed influent: Undo brings it back"  # no refusal after it

    page.get_by_role("button", name="Save", exact=True).click()
    expect(page.get_by_text(re.compile("^[Ss]aved"))).to_be_visible()
    assert "tank1.out" in sensed.read_text() and "probe.measured" in sensed.read_text()
    open_file(spec)
    _counts(page, 10, 11)
    open_file(sensed)
    _counts(page, 11, 13)
    expect(page.locator(EDGE)).to_have_count(13)
