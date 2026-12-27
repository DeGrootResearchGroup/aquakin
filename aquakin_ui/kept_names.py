"""What a change of model does to the species names a flowsheet keeps.

A unit moved to another model keeps its settings, and a name both models have
can stand for something else in the new one (``SNO`` is nitrate in one, nitric
oxide in another). aquakin says which names do (``kept_species``); the dialog
lists those that the moved units use.

Each function whose first argument is ``self`` takes the
:class:`~aquakin_ui.app.Editor`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import TYPE_CHECKING

from trame.widgets import html
from trame.widgets import vuetify3 as v3

if TYPE_CHECKING:
    from aquakin_ui.app import Editor


def names_in(value, name: str) -> bool:
    """Whether a setting's ``value`` names the species ``name``: as a key, an
    entry, or a word of its text (a control law's ``[SNO]``)."""
    if isinstance(value, dict):
        return any(names_in(k, name) or names_in(v, name) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(names_in(v, name) for v in value)
    return (
        isinstance(value, str) and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", value) is not None
    )


def _used_in(self: Editor, uid: str, name: str) -> list[str]:
    """Where unit ``uid`` uses species ``name``: ``feed: composition``. A table's
    columns are not read here, so an influent's table is named whenever it has one."""
    u = self.doc.units[uid]
    labels = {s["name"]: s["label"] for s in self.catalog.settings(u.kind) if s["name"] != "model"}
    found = [k for k in labels if names_in(u.settings.get(k), name)]
    if u.settings.get("series"):
        found.append("series")
    return [f"{uid}: {labels[k].lower()}" for k in dict.fromkeys(found)]


def show_kept_names(self: Editor, old: str, new: str, uids: Iterable[str]) -> None:
    """Units ``uids`` moved from model ``old`` to ``new``: list, in a dialog, each
    species they name that is something else in ``new``.

    Called right after the change, the last edit then. The answer comes later: it
    is dropped when that edit has been undone by then, and the dialog offers to
    undo it only while it is still the last one.
    """
    edit = self._history[-1]
    files = self.doc.model_files()
    ends = {
        "old": {"name": old, "path": files.get(old)},
        "new": {"name": new, "path": files.get(new)},
    }
    uids = list(uids)

    def done(changes):
        if not any(kept is edit for kept in self._history):
            return
        if isinstance(changes, Exception):
            self.say(f"could not compare the species of {old} and {new}: {changes}")
            return
        moved = [
            u
            for u in uids
            if u in self.doc.units and self.doc.units[u].settings.get("model") == new
        ]
        rows = []
        for c in changes:
            used = [w for uid in moved for w in _used_in(self, uid, c["name"])]
            if used:
                rows.append({**c, "used": used})
        self.state.kept_old, self.state.kept_new = old, new
        self.state.kept_names = rows
        self.state.kept_names_open = bool(rows)
        self.state.kept_can_undo = self._history[-1] is edit
        self._kept_edit = edit

    self._off_page(lambda: self.worker.request("kept_species", **ends), done)


def init_kept_names(self: Editor) -> None:
    """The dialog's state, closed and empty."""
    self.state.kept_names = []
    self.state.kept_names_open = False
    self.state.kept_can_undo = False
    self.state.kept_old = self.state.kept_new = ""


def undo_model_change(self: Editor) -> None:
    """Close the dialog and take the change of model back, unless the flowsheet has
    been edited since (in another window): Undo would take back that edit instead."""
    self.state.kept_names_open = False
    if self._history and self._history[-1] is self._kept_edit:
        self.undo()
    else:
        self.say("the flowsheet was edited since the change of model: use Undo to go back")


def kept_names_dialog(self: Editor) -> None:
    """The names kept that mean something else, each in both models, and where they are used."""
    init_kept_names(self)
    with v3.VDialog(v_model=("kept_names_open",), max_width=640):
        with v3.VCard(title="Same name, another meaning or unit"):
            with v3.VCardText():
                html.Div(
                    "In {{ kept_new }} these names stand for something else than in {{ kept_old }}, "
                    "or are in another unit. Their values were kept as they are: check each one.",
                    classes="mb-3",
                )
                with v3.VTable(density="compact"):
                    with html.Thead():
                        with html.Tr():
                            html.Th("Name")
                            html.Th("In {{ kept_old }}")
                            html.Th("In {{ kept_new }}")
                            html.Th("Used in")
                    with html.Tbody():
                        with html.Tr(v_for="k in kept_names", key="k.name"):
                            html.Td("{{ k.name }}", classes="font-weight-medium")
                            html.Td("{{ k.old.description }}, {{ k.old.unit }}")
                            html.Td("{{ k.new.description }}, {{ k.new.unit }}")
                            html.Td("{{ k.used.join('; ') }}")
            with v3.VCardActions():
                v3.VSpacer()
                v3.VBtn(
                    "Undo the change of model",
                    v_if=("kept_can_undo",),
                    click=lambda: undo_model_change(self),
                    variant="text",
                    classes="text-none",
                )
                v3.VBtn(
                    "Close",
                    click="kept_names_open = false",
                    color="primary",
                    variant="flat",
                    classes="text-none",
                )
