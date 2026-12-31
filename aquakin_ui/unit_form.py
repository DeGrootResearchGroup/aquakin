"""The unit form: drawing it for the selected unit, its Apply button, the
choices that redraw it, confirming or cancelling an Apply, and sending its rows again.

Apply, and a choice that changes which rows the form has (an aeration mode, a
model), are applied by Python, which sends the form's rows back. Until they
arrive the page marks a row ``waiting`` and takes no input: anything entered
meanwhile would be overwritten by them. So rows always come back, the redrawn
form or, when the form cannot be applied, the form as it was. Each function
is bound onto :class:`~aquakin_ui.app.Editor` as a method (``self`` is the
editor).
"""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING

from aquakin_ui import forms
from aquakin_ui.icons import SVG, category_colour, icon_name
from aquakin_ui.kept_names import show_kept_names

if TYPE_CHECKING:
    from aquakin_ui.app import Editor


def apply_form(self: Editor, rows: list[dict]) -> None:
    """The Apply button: read ``rows``, the page's rows when it was pressed.

    The form is drawn again on every path, applied or not (a field cannot be
    read, or the removal of wired ports waits on the user's confirmation), so
    the page's ``waiting`` mark is always cleared.
    """
    if self.apply_properties(rows):
        reset_form(self)
    else:
        resend_rows(self, rows)


def reshape_form(self: Editor, rows: list[dict], i: int, value) -> None:
    """A choice that changes which rows the form has (aeration mode, model).

    ``rows`` are the page's rows when the choice was made and ``i`` the
    choice's row. When the choice is not applied (a field cannot be read, or
    it waits on the user confirming the connections it removes, which then
    redraws the form) they are drawn again unchanged.
    """
    uid = self.state.selected
    before = self.doc.units[uid].settings.get("model") if uid in self.doc.units else None
    if not self.apply_properties(
        [{**r, "value": value} if j == i else r for j, r in enumerate(rows)]
    ):
        resend_rows(self, rows)
        return
    follow_model(self, uid, before)
    # The new rows may suggest values the old ones could not (the aerated
    # species of the unit's model): take them, so the unit builds at once.
    try:
        _, settings = forms.read_rows(self.doc, uid, self.state.sel_rows)
    except ValueError:
        return
    if settings != self.doc.units[uid].settings:
        self.doc.apply(uid, settings, self.doc.units[uid].label)
        self.publish()


def follow_model(self: Editor, uid: str, before: str | None) -> None:
    """After the form moved unit ``uid`` from the model ``before``: the settings
    that depend on the model follow (:func:`~aquakin_ui.forms.with_model`), part
    of the same edit."""
    u = self.doc.units[uid]
    model = u.settings.get("model")
    if before is None or not model or model == before:
        return
    settings = forms.with_model(
        u.settings,
        model,
        self.model_info(model),
        self.catalog.settings(u.kind),
        self.model_info(before),
    )
    if settings != u.settings:
        self.doc.apply(uid, settings, u.label)
        self.publish()
    show_kept_names(self, before, model, [uid])


def resend_rows(self: Editor, rows: list[dict]) -> None:
    """Draw ``rows`` in the form again without their ``waiting`` marks.

    trame sends a value only when it differs from the one it last pushed, and
    the page keeps what it holds (edits just declined, a choice marked waiting)
    until it is sent something new, so the rows carry a new revision mark.
    """
    self._form_revision += 1
    rows = [{k: v for k, v in r.items() if k != "waiting"} for r in rows]
    if rows:
        rows[0] = {**rows[0], "revision": self._form_revision}
        self.state.sel_rows = rows


def draw_form(self: Editor, rows: list[dict]) -> None:
    """Draw ``rows``, the selected unit's form read from the document, unless
    they are the rows last drawn.

    A redraw of the flowsheet (a checks round ending, a unit moved) reads the
    form again; when the unit's settings are unchanged, the page keeps what it
    holds, its unapplied edits and their mark (``sel_dirty``) included. This is
    compared here, with the rows last drawn, not left to trame's comparison
    with its last push: rows sent again with a revision mark (`resend_rows`)
    are a push the document's rows never equal.
    """
    if rows == self._drawn_rows:
        return
    self._drawn_rows = rows
    self.state.sel_rows = rows
    self.state.sel_errors = {}
    mark_applied(self)


def reset_form(self: Editor) -> None:
    """Draw the selected unit's form as the document has it, whatever the page
    holds: after Apply, or when the user keeps the unit as it was."""
    self.state.sel_errors = {}
    mark_applied(self)
    resend_rows(self, self._drawn_rows or [])


def mark_applied(self: Editor) -> None:
    """Clear the page's mark of unapplied edits (``sel_dirty``), whatever
    Python last heard of it.

    The page sends a request (Apply, a selection) at once, but queues its
    state updates behind Python's answers to its earlier messages, so the
    ``true`` it set while typing can reach Python after the request that
    applies the edits. Python then holds ``False``, trame (which sends only a
    value that differs from its last push) sends nothing, and the page keeps
    ``true``. So trame is made to forget its last push, and ``False`` is sent.

    It goes in the same message as the form's new rows: an edit made between
    two messages would be marked as none, and lost at the next selection. So
    nothing is flushed here.
    """
    self.state.sel_dirty = False
    self.state.dirty("sel_dirty")
    with suppress(KeyError):  # trame-server before 4.1, asked twice before a push (Apply)
        self.server.clear_state_client_cache("sel_dirty")


def use_model(self: Editor, old: str, new: str, pending: list[dict] | None = None) -> None:
    """Move the units on model ``old`` that are wired to the selected unit
    without a translator to ``new``, its model, as one edit (one Undo): those
    units must share a model, and the form edits one unit at a time.

    The form's unapplied edits (``pending``) are applied first; nothing changes
    when they cannot be.
    """
    if not self._apply_pending(pending):
        return
    group = self.doc.wired_without_translator(self.state.selected)
    moved = [
        u for u, unit in self.doc.units.items() if u in group and unit.settings.get("model") == old
    ]
    if not moved:
        return
    self._remember()
    info, old_info = self.model_info(new), self.model_info(old)
    for uid in moved:
        u = self.doc.units[uid]
        moved_settings = forms.with_model(
            u.settings, new, info, self.catalog.settings(u.kind), old_info
        )
        self.doc.apply(uid, moved_settings, u.label)
    self.publish()
    count = f"{len(moved)} unit" + ("" if len(moved) == 1 else "s")
    self.say(f"{count} moved from {old} to {new}: Undo brings them back", error=False)
    show_kept_names(self, old, new, moved)


def refresh_selection(self: Editor) -> None:
    uid = self.state.selected
    if uid not in self.doc.units:
        self.draw_form([])
        return
    u = self.doc.units[uid]
    k = self.catalog.kind(u.kind)
    self.state.sel_kind = k["label"]
    self.state.sel_summary = k["summary"]
    self.state.sel_icon = SVG[icon_name(u.kind, u.settings)]
    self.state.sel_colour = category_colour(k["category"])
    self.state.sel_check, self.state.sel_error = self.unit_status(uid)
    self.draw_form(forms.rows_for(self.doc, uid, self.model_info))
    self.state.focus_help = ""


def confirm_apply(self: Editor) -> None:
    """Apply the form the user confirmed, removing the listed connections."""
    rows, self._pending_rows = self._pending_rows, None
    if rows is not None:
        self.apply_properties(rows, confirmed=True)


def cancel_apply(self: Editor) -> None:
    """Keep the unit as it was; the form shows its settings again."""
    self._pending_rows = None
    self.state.confirm_open = False
    self.refresh_selection()
    self.reset_form()
