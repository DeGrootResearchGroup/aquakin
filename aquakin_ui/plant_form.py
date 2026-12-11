"""The plant settings panel: the flowsheet's plant-wide options (its clock,
temperature model and recycle settings), shown in the Unit tab while no unit is
selected.

Each option is applied as it is changed (a choice when it is picked, a number
when its field loses focus or Enter is pressed), as one edit Undo takes back;
the page sends no keystroke. A field that cannot be read keeps its text and
shows the error, and the options stay as they were. Each function is bound onto
:class:`~aquakin_ui.app.Editor` as a method (``self`` is the editor).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from aquakin_ui import forms

if TYPE_CHECKING:
    from aquakin_ui.app import Editor


def init_plant_state(self: Editor) -> None:
    """The page state of the panel: its rows and each field's error."""
    self.state.plant_rows = []
    self.state.plant_errors = {}


def refresh_plant_form(self: Editor) -> None:
    """Draw the panel's rows as the document has them, unless they are the rows
    last drawn (a redraw of the flowsheet must not overwrite a field being
    typed in). Rows that change clear the fields' errors: their text is replaced."""
    rows = forms.plant_rows(self.doc)
    if rows == self._drawn_plant_rows:
        return
    self._drawn_plant_rows = rows
    self.state.plant_rows = rows
    self.state.plant_errors = {}


def set_plant_option(self: Editor, key: str, value) -> None:
    """Apply the field of option ``key``, holding ``value``, to the flowsheet.

    An unreadable value is shown as the field's error and changes nothing; a
    value equal to the option as it is makes no edit.
    """
    try:
        options = forms.read_plant_option(self.doc, key, value)
    except forms.FieldError as exc:
        self.state.plant_errors = {**self.state.plant_errors, key: [str(exc)]}
        return
    self.state.plant_errors = {k: v for k, v in self.state.plant_errors.items() if k != key}
    if options == self.doc.options:
        return
    self._remember()
    self.doc.set_options(options)
    self.publish()
