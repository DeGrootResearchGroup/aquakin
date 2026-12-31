"""The model panel's published parameter set: which one the flowsheet loads the
model with, and what aquakin says of it.

The choice is the flowsheet's (``parameter_set`` on its ``models:`` entry), not
the model file's: it is made at once, as one edit Undo takes back, and leaves
the panel's draft alone. What the page shows of a set (its source and
wastewater, its cautions, each value with the temperature it holds at) is the
worker's ``parameter_set`` answer as it comes. The flowsheet's own values
(``parameters`` on that entry) go on top of a set's and of the model's: the
panel names them, shows each under its parameter, and takes them off when
asked. ``self`` is the editor.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from trame.widgets import html
from trame.widgets import vuetify3 as v3

if TYPE_CHECKING:
    from aquakin_ui.app import Editor


def init_parameter_set_state(self: Editor) -> None:
    """The page state of the choice and of the set on show."""
    s = self.state
    s.model_set = ""  # the set the flowsheet names ("": the model's own values)
    s.model_sets = []  # the choices
    s.model_set_error = ""
    s.model_set_replaced = []  # the set's values the flowsheet replaces with its own
    s.model_own_values = {}  # the flowsheet's own values, as text, by parameter
    _show_set(self, None)


def _show_set(self: Editor, info: dict | None) -> None:
    """Show what the worker says of the set (``None``: no set, or not known yet)."""
    self.state.model_set_info = info and {k: v for k, v in info.items() if k != "values"}
    self.state.model_set_values = info["values"] if info else {}


def coefficients(matrix: dict) -> dict[str, dict[str, str]]:
    """A Petersen matrix's numbers, ``{reaction: {species: value}}``."""
    columns = [c["name"] for c in matrix["species"]]
    return {
        r["name"]: {s: c["value"] for s, c in zip(columns, r["cells"], strict=True)}
        for r in matrix["reactions"]
    }


def _choices(sets: list[dict]) -> list[dict]:
    """The menu: the model's own values, then each published set with the
    temperature its values hold at and the wastewater it is from."""
    return [{"title": "The model's own values", "value": ""}] + [
        {
            "title": f"{s['name']} ({s['temperature']})",
            "value": s["name"],
            "props": {"subtitle": s["wastewater"]},
        }
        for s in sets
    ]


def refresh_parameter_set(self: Editor) -> None:
    """Show the set the flowsheet loads the open model with, asking the worker
    about it only when it is not the one on show."""
    m = self._model
    if m.document is None:
        return
    model, path = m.document["name"], m.document["path"]
    name = self.doc.parameter_set(model)
    self.state.model_set = name or ""
    if name != m.shown_set:
        m.shown_set = name
        self.state.model_set_error = ""
        _show_set(self, None)
        if name is not None:
            self._off_page(
                lambda: self.worker.request(
                    "parameter_set", model=model, path=path, parameter_set=name
                ),
                lambda info: _answered(self, m, name, info),
            )
    _show_own_values(self)
    _refresh_matrix_values(self, m, name)


def _refresh_matrix_values(self: Editor, panel, name: str | None) -> None:
    """Show each coefficient's number at the values the plant runs the open model
    with: the flowsheet's own, on top of set ``name``'s or the model's. The worker
    works them out only when they are not the ones on show, and none is shown
    until it answers."""
    document = panel.document
    shown = (name, dict(self.doc.model_parameters(document["name"])))
    if shown == panel.shown_values:
        return
    panel.shown_values = shown
    if shown == (None, {}):
        self.state.model_values = coefficients(document["matrix"])
        return
    self.state.model_values = {}

    def done(matrix):
        if self._model is not panel or panel.shown_values != shown:
            return  # the panel has moved on
        if isinstance(matrix, Exception):
            self.say(f"could not work out the matrix's values: {matrix}")
        else:
            self.state.model_values = coefficients(matrix)

    self._off_page(
        lambda: self.worker.request(
            "matrix_values",
            model=document["name"],
            path=document["path"],
            parameter_set=name,
            parameters=shown[1],
        ),
        done,
    )


def _answered(self: Editor, panel, name: str, info) -> None:
    """The worker's answer about set ``name``, unless the panel has moved on."""
    if self._model is not panel or panel.shown_set != name:
        return
    if isinstance(info, Exception):
        self.state.model_set_error = str(info)
        return
    _show_set(self, info)
    _show_own_values(self)


def _show_own_values(self: Editor) -> None:
    """Show the flowsheet's own values (``parameters`` on its ``models:`` entry,
    which go on top of the model's and of a set's), and name those the chosen
    set gives too."""
    assert self._model.document is not None, "called with a model open"
    own = self.doc.model_parameters(self._model.document["name"])
    self.state.model_own_values = {n: str(v) for n, v in own.items()}
    self.state.model_set_replaced = [n for n in self.state.model_set_values if n in own]


def choose_parameter_set(self: Editor, name: str) -> None:
    """Load the model on show with the published set ``name`` (``""``: with its
    own values), as one edit of the flowsheet."""
    document = self._model.document
    if document is None or (name or None) == self.doc.parameter_set(document["name"]):
        return
    self._remember()
    self.doc.set_parameter_set(document["name"], name or None)
    self.publish()


def use_model_value(self: Editor, name: str) -> None:
    """Take the flowsheet's own value off parameter ``name`` of the model on
    show, so the model's (or its set's) is used, as one edit of the flowsheet."""
    document = self._model.document
    if document is None or name not in self.doc.model_parameters(document["name"]):
        return
    self._remember()
    self.doc.drop_model_parameters(document["name"], [name])
    self.publish()


def use_file_value(self: Editor, name: str) -> None:
    """Make the value the model's file gives parameter ``name`` the flowsheet's
    own, so it is used in place of the chosen set's, as one edit of the
    flowsheet. The field holds that value already, so typing it edits nothing."""
    document = self._model.document
    if document is None or name not in self.state.model_set_values:
        return
    value = next(
        float(p["value"])
        for p in document["parameters"]
        if (p["reaction"], p["name"]) == (None, name)
    )
    if self.doc.model_parameters(document["name"]).get(name) == value:
        return  # pressed twice
    self._remember()
    self.doc.set_model_parameter(document["name"], name, value)
    self.publish()


def use_set_values(self: Editor) -> None:
    """Take the flowsheet's own values off the parameters the chosen set gives,
    so the set's are used, as one edit of the flowsheet."""
    document = self._model.document
    if document is None or not self.state.model_set_replaced:
        return
    self._remember()
    self.doc.drop_model_parameters(document["name"], self.state.model_set_replaced)
    self.publish()


# -- the page ----------------------------------------------------------------


def _alert(text: str, show: str, kind: str) -> None:
    v3.VAlert(
        text,
        v_if=show,
        type=kind,
        variant="tonal",
        density="compact",
        classes="mt-1 text-caption",
    )


def parameter_set_choice(self: Editor) -> None:
    """The choice, and what aquakin says of the chosen set."""
    with html.Div(v_if="model_sets.length > 1 || model_set", classes="mb-2 ak-parameter-set"):
        v3.VSelect(
            label="Parameter set",
            items=("model_sets",),
            model_value=("model_set",),
            update_modelValue=(self.choose_parameter_set, "[$event]"),
            disabled=("busy",),
            density="compact",
            variant="outlined",
            hide_details=True,
            classes="mt-2",
        )
        _alert("{{ model_set_error }}", "model_set_error", "error")
        with html.Div(v_if="model_set_info", classes="text-caption mt-1 ak-parameter-set-info"):
            html.Div("{{ model_set_info.source }}", classes="font-weight-medium")
            html.Div("{{ model_set_info.wastewater }}, {{ model_set_info.temperature }}")
            html.Div(
                "It gives only some of the model's parameters; the rest are the model's own.",
                v_if="model_set_info.covers === 'partial'",
            )
            html.Div(
                "It changes some values of {{ model_set_info.based_on }}.",
                v_if="model_set_info.based_on",
            )
            html.Div("{{ n }}", v_for="n in model_set_info.notes", key="n")
            with html.Div(v_for="c in model_set_info.cautions", key="c"):
                _alert("{{ c }}", "true", "warning")
            with html.Div(v_if="model_set_replaced.length", classes="ak-parameter-set-replaced"):
                _alert(
                    "The flowsheet has its own values for {{ model_set_replaced.join(', ') }}, and "
                    "uses them in place of the set's, as values at the set's temperature.",
                    "true",
                    "warning",
                )
                v3.VBtn(
                    "Use the set's values",
                    click=self.use_set_values,
                    disabled=("busy",),
                    size="small",
                    variant="tonal",
                    classes="text-none mt-1",
                )
            html.Div(
                "{{ model_set_info.starting_point }}",
                classes="text-medium-emphasis mt-1",
            )


#: trame leaves out an attribute it has not been told of.
_ARIA_LABEL = ("aria_label", "aria-label")


def value_in_force(self: Editor) -> None:
    """Under a parameter's fields: the value the chosen set gives it, and the
    flowsheet's own value, which the plant runs with in place of both, with the
    temperature it is read at where the set's value has one.

    A button here goes once it is pressed, so it gives the focus to the row's
    value field, for the keyboard to stay in the row."""

    def press(handler, name: str) -> str:
        return (
            f"trigger('{self.server.trigger_name(handler)}', [{name}]); "
            "$event.currentTarget.closest('.ak-parameter').querySelector('input').focus();"
        )

    key = "(p.reaction ? p.reaction + '.' : '') + p.name"
    temperature = f"(model_set_info?.temperatures || {{}})[{key}]"
    with html.Div(
        v_if="!p.new && !p.reaction && model_set_values[p.name]",
        classes="text-caption ak-set-value",
    ):
        html.Span(
            "The parameter set gives {{ model_set_values[p.name] }}",
            classes="text-medium-emphasis",
        )
        v3.VBtn(
            "Use the model's value",
            v_if=f"!model_own_values[{key}]",
            click=press(self.use_file_value, "p.name"),
            disabled=("busy",),
            __properties=[_ARIA_LABEL],
            aria_label=("`Use the model's value for ${p.name}`",),
            title="Use the value in the model's file, as a value at the set's temperature",
            size="x-small",
            variant="tonal",
            classes="text-none ml-1",
        )
    with html.Div(
        v_if=f"!p.new && model_own_values[{key}]",
        classes="text-caption ak-own-value",
    ):
        html.Span(
            "The plant uses {{ model_own_values[" + key + "] }}, the flowsheet's own value"
            "{{ " + temperature + " ? ', taken at the set\\'s ' + " + temperature + " : '' }}. "
            "A value typed here replaces it."
        )
        v3.VBtn(
            "Drop it",
            click=press(self.use_model_value, key),
            disabled=("busy",),
            __properties=[_ARIA_LABEL],
            aria_label=(f"`Drop it: ${{{key}}}`",),
            title="Use the model's value, or its parameter set's",
            size="x-small",
            variant="tonal",
            classes="text-none ml-1",
        )
