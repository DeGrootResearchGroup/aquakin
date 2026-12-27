"""The model panel's page: the Model tab and the dialog that names a new model.

The draft (``model_draft``) is edited in the browser and sent whole when a
field loses focus, never on each keystroke; Python's answers come back in
state of their own (``model_errors``, ``model_pointers``, ``model_uses``,
``model_offers``), so a round of checks never redraws what is being typed.
Each builder is bound onto :class:`~aquakin_ui.app.Editor` as a method
(``self`` is the editor).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from trame.widgets import html
from trame.widgets import vuetify3 as v3

from aquakin_ui.parameter_sets import parameter_set_choice, value_in_force
from aquakin_ui.repeated import add_button, bound, redraw

if TYPE_CHECKING:
    from aquakin_ui.app import Editor

#: A field of the draft changed in the browser: Apply turns "Apply changes".
_DIRTY = "model_dirty = true"

#: A new parameter row, as the page appends it.
_NEW_PARAMETER = "{name: '', reaction: null, value: '', units: '', description: '', new: true}"

#: The panel's own errors stop Apply until they are fixed.
_HAS_ERRORS = "Object.keys(model_errors).length > 0 || model_general.length > 0"


def _field(key: str, send: str, **kwargs) -> None:
    """A text field of the draft, with aquakin's error for page key ``key`` (a
    template expression) under it, and a caret at the error's position."""
    v3.VTextField(
        error_messages=(f"model_errors[{key}] || []",),
        update_focused=send,
        density="compact",
        variant="outlined",
        hide_details="auto",
        persistent_placeholder=True,
        **kwargs,
    )
    html.Pre(
        f"{{{{ model_pointers[{key}] }}}}",
        v_if=f"model_pointers[{key}]",
        classes="text-caption text-error mb-1 ak-pointer",
    )
    html.Div(
        f"{{{{ model_uses[{key}] }}}}",
        v_if=f"model_uses[{key}]",
        classes="text-caption text-medium-emphasis mb-1",
    )


def _model_panel(self: Editor) -> None:
    # Sent when a field loses focus, and only once something was edited. (A
    # handler with no ';' is compiled as one expression, where 'if' cannot stand.)
    edited = f"trigger('{self.server.trigger_name(self.model_edited)}', [model_draft]);"
    send = f"if (!$event && model_dirty) {{ {edited} }}"
    html.Div(
        "No unit uses a model yet.",
        v_if="!model_choices.length",
        classes="text-body-2 text-medium-emphasis",
    )
    with html.Div(v_else=True, classes="ak-model"):
        v3.VSelect(
            label="Model",
            items=("model_choices",),
            model_value=("model_name",),
            update_modelValue=(self.open_model, "[$event]"),
            disabled=("model_dirty || busy",),
            title="Apply or discard the edits to choose another model",
            density="compact",
            variant="outlined",
            hide_details=True,
            classes="mb-1",
        )
        parameter_set_choice(self)
        with html.Div(classes="d-flex ga-2 mb-2"):
            html.Div("{{ model_source }}", classes="text-caption text-medium-emphasis")
            v3.VBtn(
                "Matrix",
                click="model_matrix_open = true",
                disabled=("!model_matrix",),
                title="Edit the model as a Petersen matrix",
                prepend_icon="mdi-table",
                size="small",
                variant="tonal",
                classes="text-none flex-shrink-0 ak-matrix-open",
            )
        _matrix_dialog(self, f"if (model_dirty) {{ {edited} }}")
        with html.Div(classes="d-flex ga-2 mb-2"):
            v3.VBtn(
                "Apply",
                click=(self.apply_model, "[model_draft, sel_dirty ? sel_rows : null]"),
                disabled=(f"!model_dirty || busy || {_HAS_ERRORS}",),
                color="primary",
                variant=("model_dirty ? 'flat' : 'tonal'",),
                classes="text-none flex-grow-1",
            )
            v3.VBtn(
                "Discard edits",
                v_if="model_dirty",
                click=self.discard_model_edits,
                variant="text",
                classes="text-none",
            )
        html.Div(
            "aquakin loaded and compiled the edited model.",
            v_if="model_valid",
            classes="text-caption text-success mb-2",
        )
        v3.VAlert(
            "{{ m }}",
            v_for="m in model_general",
            key="m",
            type="error",
            variant="tonal",
            density="compact",
            classes="mb-2 text-caption",
        )
        _offers(self)
        _species(self, send)
        _reactions(self, send)
        _parameters(self, send)
        with v3.VSheet(rounded=True, border=True, classes="pa-2 mt-2 text-caption"):
            html.Div("Names an expression may use", classes="font-weight-medium mb-1")
            with html.Div(v_for="(names, what) in model_names", key="what"):
                html.Span("{{ what }}: ", classes="font-weight-medium")
                html.Span("{{ names.join(', ') }}", classes="text-medium-emphasis")


def _offers(self: Editor) -> None:
    """A button per parameter an edited rate names that the model lacks, which
    adds it to the draft."""
    with html.Div(v_if="model_offers.length", classes="mb-2"):
        v3.VBtn(
            "Add parameter {{ n }}",
            v_for="n in model_offers",
            key="n",
            click=(self.add_model_parameter, "[model_draft, n]"),
            prepend_icon="mdi-plus",
            size="small",
            variant="tonal",
            color="primary",
            classes="text-none mr-1 mb-1 ak-offer",
        )


def _new_parameters(send: str) -> None:
    """The parameters the draft adds, a row each (name, value, units), so a
    rate typed in the matrix can be given the parameter it names there."""
    with (
        html.Template(v_for="(p, pi) in model_draft.parameters", key="pi"),
        html.Div(v_if="p.new", classes="d-flex ga-2 mb-2 ak-matrix-parameter"),
    ):
        for name, width in (("name", "16ch"), ("value", "12ch"), ("units", "12ch")):
            v3.VTextField(
                label=f"new parameter's {name}" if name == "name" else name,
                error_messages=("model_errors['param.' + pi] || []",) if name == "name" else None,
                density="compact",
                variant="outlined",
                hide_details="auto",
                update_focused=f"if (!$event) {{ {send} }}",
                style=f"flex: 0 0 {width};",
                **bound(f"p.{name}", "model_draft", _DIRTY),
            )


#: A cell that stays in view while the matrix scrolls: the reaction names to the
#: left and the species along the top.
_STICKY = "position: sticky; background: rgb(var(--v-theme-surface));"

#: Coefficients, species and rates in the page's monospaced face.
_MONO = "font-family: var(--ak-mono);"

#: A cell's padding: narrower than Vuetify's, so a wide model fits more columns.
_PAD = "padding: 4px 8px;"

#: A coefficient or a species sits over the middle of its column.
_MIDDLE = "text-align:center;"


def _matrix_dialog(self: Editor, send: str) -> None:
    """The model as a Petersen matrix: a row per reaction, a column per species
    and the rate. As written, it is the draft, edited cell by cell (a typed
    value adds a coefficient, an emptied one removes it) with its reactions
    added and removed; as values, the coefficients of the model as last saved,
    at its default parameters, read only."""
    with v3.VDialog(v_model=("model_matrix_open",), max_width="95vw", scrollable=True):
        with v3.VCard(v_if="model_matrix", classes="ak-matrix"):
            with v3.VCardTitle(classes="d-flex ga-3 flex-wrap"):
                html.Span("{{ model_name }} as a Petersen matrix")
                v3.VSpacer()
                with v3.VBtnToggle(
                    v_model=("model_matrix_view",),
                    mandatory=True,
                    density="compact",
                    variant="outlined",
                    divided=True,
                ):
                    v3.VBtn("As written", value="written", classes="text-none ak-matrix-written")
                    v3.VBtn("Values", value="values", classes="text-none ak-matrix-values")
            html.Div(
                "Type a coefficient into any cell; empty a cell to remove it. A cell "
                "aquakin cannot read is marked: hover it for why.",
                v_if="model_matrix_view === 'written'",
                classes="px-6 pb-2 text-caption text-medium-emphasis",
            )
            html.Div(
                "Showing the saved model: apply or discard the edits to see them here.",
                v_if="model_matrix_view === 'values' && model_dirty",
                classes="px-6 text-caption text-warning",
            )
            html.Div(
                "Values at the model's {{ model_set ? 'parameters, with ' + model_set : "
                "'default parameters' }}; a blank cell is a reaction "
                "that does not change the species. Hover a cell for it as written.",
                v_if="model_matrix_view === 'values'",
                classes="px-6 pb-2 text-caption text-medium-emphasis",
            )
            v3.VAlert(
                "{{ m }}",
                v_for="m in model_general",
                key="m",
                type="error",
                variant="tonal",
                density="compact",
                classes="mx-6 mb-2 text-caption",
            )
            with html.Div(v_if="model_matrix_view === 'written'", classes="px-6"):
                _offers(self)
                _new_parameters(send)
            _grid(self, send)
            _matrix_table()
            with v3.VCardActions():
                v3.VBtn(
                    "Add a reaction",
                    v_if="model_matrix_view === 'written'",
                    click=(self.add_model_reaction, "[model_draft]"),
                    prepend_icon="mdi-plus",
                    variant="text",
                    classes="text-none ak-matrix-add",
                )
                v3.VSpacer()
                v3.VBtn(
                    "Discard edits",
                    v_if="model_dirty",
                    click=self.discard_model_edits,
                    variant="text",
                    classes="text-none",
                )
                v3.VBtn(
                    "Apply",
                    click=(self.apply_model, "[model_draft, sel_dirty ? sel_rows : null]"),
                    disabled=(f"!model_dirty || busy || {_HAS_ERRORS}",),
                    color="primary",
                    variant=("model_dirty ? 'flat' : 'tonal'",),
                    classes="text-none ak-matrix-apply",
                )
                v3.VBtn("Close", click="model_matrix_open = false", classes="text-none")


#: Vuetify's border shade (a CSS variable, its name fixed by Vuetify).
_EDGE = "--v-border-color"

#: A cell typed into: a small box in the matrix's monospaced face.
_BOX = (
    "padding: 2px 4px; border-radius: 4px; "
    f"border: 1px solid rgba(var({_EDGE}), var(--v-border-opacity)); "
    "background: transparent; font: inherit;"
)

#: A cell whose value aquakin cannot read.
_WRONG = "border: 1px solid rgb(var(--v-theme-error));"


def _box(field: str, send: str, value: str, least: int, **kwargs) -> None:
    """A text box of the matrix bound to ``value`` (a template expression into
    the draft), wide enough for what it holds and at least ``least``
    characters, marked when aquakin reports an error for page key ``field``
    (a template expression), whose title is that error. The draft is redrawn
    and sent when the box loses focus (a nested change does not redraw the
    page)."""
    title = kwargs.pop("title", "''")
    html.Input(
        v_model=value,
        size=(f"Math.max({least}, String({value} || '').length + 1)",),
        input=_DIRTY,
        blur=f"model_draft = {{...model_draft}}; {send}",
        title=(f"model_errors[{field}] || {title}",),
        style=(f"'{_BOX} {_MONO}' + (model_errors[{field}] ? '{_WRONG}' : '')",),
        **kwargs,
    )


def _grid(self: Editor, send: str) -> None:
    """The draft as a matrix to edit: a row per reaction (a new one's name a
    box), a box per species and the rate, and a button that removes the row."""
    top = f"{_STICKY} {_PAD} top: 0;"
    with (
        html.Div(
            v_if="model_matrix_view === 'written'",
            style="max-height: 70vh; overflow: auto;",
            classes="ak-matrix-scroll",
        ),
        html.Table(
            classes="text-body-2 ak-grid",
            style="border-collapse: separate; border-spacing: 0; min-width: 100%;",
        ),
    ):
        with html.Thead():
            with html.Tr():
                html.Th(
                    "reaction",
                    classes="border-b",
                    style=f"{top} left: 0; z-index: 3; text-align: left;",
                )
                with html.Th(
                    v_for="s in model_draft.species",
                    key="s.name",
                    classes="text-no-wrap border-b ak-grid-species",
                    style=f"{top} {_MIDDLE} z-index: 2;",
                ):
                    with html.Div(style=_MIDDLE):
                        html.Span("{{ s.name }}", style=_MONO)
                        v3.VBtn(
                            icon="mdi-close",
                            size="x-small",
                            density="compact",
                            variant="text",
                            title=("'Remove ' + s.name + ' from the model'",),
                            click=(self.remove_model_species, "[model_draft, s.name]"),
                            classes="ak-grid-species-remove",
                        )
                    html.Div("{{ s.units }}", classes="text-caption text-medium-emphasis")
                html.Th("rate", classes="border-b", style=f"{top} z-index: 2; text-align: left;")
                html.Th("", classes="border-b", style=f"{top} z-index: 2;")
        with html.Tbody():
            with html.Tr(v_for="(r, ri) in model_draft.reactions", key="ri", classes="ak-grid-row"):
                with html.Td(
                    classes="text-no-wrap font-weight-medium border-b",
                    style=f"{_STICKY} {_PAD} left: 0; z-index: 1;",
                ):
                    html.Span("{{ r.name }}", v_if="!r.new")
                    _box(
                        "'name.' + ri",
                        send,
                        "r.name",
                        14,
                        v_else=True,
                        placeholder="name",
                        classes="ak-grid-name",
                    )
                with html.Td(
                    v_for="s in model_draft.species",
                    key="s.name",
                    classes="border-b",
                    style=_PAD,
                ):
                    # The entry of this species: the draft holds one per species,
                    # those the reaction names first.
                    _box(
                        "'stoich.' + ri + '.' + ei",
                        send,
                        "r.stoichiometry[ei].value",
                        4,
                        v_for="ei in [r.stoichiometry.findIndex(e => e.species === s.name)]",
                        key="ei",
                        title=(
                            "((model_values[r.name] || {})[s.name] ? "
                            "'= ' + model_values[r.name][s.name] : '')"
                        ),
                        classes="ak-grid-cell",
                    )
                with html.Td(classes="border-b", style=_PAD):
                    _box(
                        "'rate.' + ri",
                        send,
                        "r.rate",
                        24,
                        placeholder="rate",
                        classes="ak-grid-rate",
                    )
                with html.Td(classes="border-b", style=_PAD):
                    v3.VBtn(
                        icon="mdi-delete-outline",
                        size="small",
                        variant="text",
                        title="Remove this reaction",
                        click=(self.remove_model_reaction, "[model_draft, ri]"),
                        classes="ak-grid-remove",
                    )


def _matrix_table() -> None:
    # One box scrolls both ways, so the header row (``top``) and the reaction
    # names (``left``) stay in view by ``sticky``, and the table takes only the
    # height its rows need.
    top = f"{_STICKY} {_PAD} top: 0;"
    with (
        html.Div(
            v_if="model_matrix_view === 'values'",
            style="max-height: 70vh; overflow: auto;",
            classes="ak-matrix-scroll",
        ),
        html.Table(
            classes="text-body-2",
            style="border-collapse: separate; border-spacing: 0; min-width: 100%;",
        ),
    ):
        with html.Thead():
            with html.Tr():
                html.Th(
                    "reaction",
                    classes="border-b",
                    style=f"{top} left: 0; z-index: 3; text-align: left;",
                )
                with html.Th(
                    v_for="s in model_matrix.species",
                    key="s.name",
                    classes="text-no-wrap border-b",
                    style=f"{top} {_MIDDLE} z-index: 2;",
                ):
                    html.Div("{{ s.name }}", style=_MONO)
                    html.Div("{{ s.units }}", classes="text-caption text-medium-emphasis")
                html.Th(
                    "rate",
                    classes="text-no-wrap border-b",
                    style=f"{top} z-index: 2; text-align: left;",
                )
        with html.Tbody():
            with html.Tr(
                v_for="r in model_matrix.reactions", key="r.name", classes="ak-matrix-row"
            ):
                html.Td(
                    "{{ r.name }}",
                    classes="text-no-wrap font-weight-medium border-b",
                    style=f"{_STICKY} {_PAD} left: 0; z-index: 1;",
                )
                html.Td(
                    "{{ c.value }}",
                    v_for="(c, ci) in r.cells",
                    key="ci",
                    title=("c.text",),
                    classes="text-no-wrap border-b ak-matrix-cell",
                    style=f"{_MONO} {_PAD} {_MIDDLE}",
                )
                html.Td(
                    "{{ r.rate }}",
                    classes="text-caption text-no-wrap border-b ak-matrix-rate",
                    style=f"{_MONO} {_PAD}",
                )


#: The model's species the draft removes, in the model's order.
_REMOVED = (
    "(model_matrix ? model_matrix.species : []).map(s => s.name)"
    ".filter(n => !model_draft.species.some(d => d.name === n))"
)


def _species(self: Editor, send: str) -> None:
    """The model's species (a chip each, closed to remove it), those the draft
    removes, a form per species it adds, and a name to add one by: aquakin
    fills its phase and units in, and the form shows what it reports."""
    html.Div("Species", classes="text-overline")
    with html.Div(classes="d-flex flex-wrap ga-1 mb-1"):
        v3.VChip(
            "{{ d.name }}",
            v_for="d in model_draft.species.filter(d => !d.new)",
            key="d.name",
            title=("d.units + ', ' + d.phase + (d.description ? ': ' + d.description : '')",),
            closable=True,
            close_label=("'Remove ' + d.name",),
            click_close=(self.remove_model_species, "[model_draft, d.name]"),
            size="small",
            label=True,
            style=_MONO,
            classes="ak-species",
        )
    html.Div(
        "Removed by these edits: {{ " + _REMOVED + ".join(', ') }}",
        v_if=f"{_REMOVED}.length",
        classes="text-caption text-warning mb-1 ak-species-removed",
    )
    with html.Template(v_for="(d, k) in model_draft.species", key="d.name"):
        _new_species(self, send)
    with html.Div(classes="d-flex align-start ga-1 mb-2"):
        v3.VTextField(
            v_model=("model_species_name",),
            label="name of a species to add",
            error_messages=("model_species_error ? [model_species_error] : []",),
            density="compact",
            variant="outlined",
            hide_details="auto",
            keyup_enter=(self.add_model_species, "[model_draft, model_species_name]"),
            classes="ak-species-name",
        )
        v3.VBtn(
            "Add",
            click=(self.add_model_species, "[model_draft, model_species_name]"),
            disabled=("!model_species_name.trim() || busy",),
            prepend_icon="mdi-plus",
            variant="tonal",
            classes="text-none mt-1 ak-species-add",
        )


def _new_species(self: Editor, send: str) -> None:
    """The form of species ``d`` (row ``k``) when the draft adds it: units,
    phase, default concentration, description and, for a model with
    ``composition:``, its content of each element."""
    key = "'species.' + k"
    with v3.VSheet(v_if="d.new", border=True, rounded=True, classes="pa-2 mb-2 ak-new-species"):
        with html.Div(classes="d-flex align-start"):
            html.Span("new species {{ d.name }}", classes="text-body-2 font-weight-medium")
            v3.VSpacer()
            v3.VBtn(
                icon="mdi-delete-outline",
                size="small",
                variant="text",
                title="Do not add this species",
                click=(self.remove_model_species, "[model_draft, d.name]"),
                classes="ak-new-species-remove",
            )
        html.Div(
            f"{{{{ model_errors[{key} + '.name'] || model_errors[{key}] }}}}",
            v_if=f"model_errors[{key} + '.name'] || model_errors[{key}]",
            classes="text-caption text-error mb-1",
        )
        with html.Div(classes="d-flex ga-1 mb-1"):
            _field(
                f"{key} + '.units'",
                send,
                label="units",
                style="flex: 1 1 0;",
                **bound("d.units", "model_draft", _DIRTY),
            )
            v3.VSelect(
                label="phase",
                items=("model_phases",),
                error_messages=(f"model_errors[{key} + '.phase'] || []",),
                update_focused=send,
                density="compact",
                variant="outlined",
                hide_details="auto",
                style="flex: 1 1 0;",
                **bound("d.phase", "model_draft", _DIRTY),
            )
        _field(
            f"{key} + '.default_concentration'",
            send,
            label="default concentration",
            classes="mb-1",
            **bound("d.default_concentration", "model_draft", _DIRTY),
        )
        v3.VTextField(
            label="description",
            density="compact",
            variant="outlined",
            hide_details=True,
            update_focused=send,
            classes="mb-1",
            **bound("d.description", "model_draft", _DIRTY),
        )
        with html.Div(v_if="d.composition"):
            html.Div(
                "content of each element (empty: none)",
                classes="text-caption text-medium-emphasis",
            )
            html.Div(
                f"{{{{ model_errors[{key} + '.composition'] }}}}",
                v_if=f"model_errors[{key} + '.composition']",
                classes="text-caption text-error",
            )
            with html.Div(classes="d-flex flex-wrap ga-1"):
                with html.Div(
                    v_for="element in model_elements", key="element", style="flex: 0 0 31%;"
                ):
                    _field(
                        f"{key} + '.composition.' + element",
                        send,
                        label=("element",),
                        **bound("d.composition[element]", "model_draft", _DIRTY),
                    )


def _reactions(self: Editor, send: str) -> None:
    html.Div("Reactions", classes="text-overline")
    with v3.VSheet(
        v_for="(r, ri) in model_draft.reactions",
        key="ri",
        border=True,
        rounded=True,
        classes="pa-2 mb-2 ak-reaction",
    ):
        with html.Div(classes="d-flex align-start ga-1"):
            with html.Div(classes="flex-grow-1"):
                html.Div("{{ r.name }}", v_if="!r.new", classes="text-body-2 font-weight-medium")
                html.Div(
                    "{{ r.description }}",
                    v_if="!r.new",
                    classes="text-caption text-medium-emphasis mb-1",
                )
            v3.VBtn(
                icon="mdi-delete-outline",
                size="small",
                variant="text",
                title="Remove this reaction",
                click=(self.remove_model_reaction, "[model_draft, ri]"),
                classes="ak-reaction-remove",
            )
        with html.Div(v_if="r.new"):
            _field(
                "'name.' + ri",
                send,
                label="name of the new reaction",
                classes="mb-1 ak-reaction-name",
                **bound("r.name", "model_draft", _DIRTY),
            )
            v3.VTextField(
                label="description",
                density="compact",
                variant="outlined",
                hide_details=True,
                update_focused=send,
                classes="mb-1",
                **bound("r.description", "model_draft", _DIRTY),
            )
        _field(
            "'rate.' + ri",
            send,
            label="rate",
            classes="mb-1 ak-rate",
            **bound("r.rate", "model_draft", _DIRTY),
        )
        html.Div("stoichiometry", classes="text-caption text-medium-emphasis")
        with html.Div(classes="d-flex flex-wrap ga-1"):
            # A species the reaction names, or one given a value here or in the matrix.
            with html.Div(
                v_for="(e, ei) in r.stoichiometry",
                key="e.species",
                v_show="e.listed || e.value",
                style="flex: 0 0 48%;",
            ):
                _field(
                    "'stoich.' + ri + '.' + ei",
                    send,
                    label=("e.species",),
                    **bound("e.value", "model_draft", _DIRTY),
                )
        v3.VSelect(
            label="add a coefficient for",
            items=("r.stoichiometry.filter(e => !e.listed && !e.value).map(e => e.species)",),
            model_value=None,
            update_modelValue=(
                "r.stoichiometry.find(e => e.species === $event).listed = true"
                f"{redraw('model_draft')}"
            ),
            density="compact",
            variant="outlined",
            hide_details=True,
            classes="mt-1 ak-add-coefficient",
        )
    v3.VBtn(
        "Add a reaction",
        click=(self.add_model_reaction, "[model_draft]"),
        prepend_icon="mdi-plus",
        size="small",
        variant="text",
        classes="text-none mb-2 ak-reaction-add",
    )


def _parameters(self: Editor, send: str) -> None:
    html.Div("Parameters", classes="text-overline")
    with html.Div(v_for="(p, pi) in model_draft.parameters", key="pi", classes="mb-2 ak-parameter"):
        with html.Div(v_if="!p.new", classes="text-body-2"):
            html.Span("{{ p.name }}", classes="font-weight-medium")
            html.Span(
                " (reaction {{ p.reaction }})",
                v_if="p.reaction",
                classes="text-caption text-medium-emphasis",
            )
        _field(
            "'param.' + pi",
            send,
            v_if="p.new",
            label="name",
            classes="mb-1",
            **bound("p.name", "model_draft", _DIRTY),
        )
        with html.Div(classes="d-flex ga-1"):
            for name, flex in (("value", "0 0 34%"), ("units", "1 1 0")):
                v3.VTextField(
                    label=name,
                    density="compact",
                    variant="outlined",
                    hide_details=True,
                    update_focused=send,
                    style=f"flex: {flex};",
                    **bound(f"p.{name}", "model_draft", _DIRTY),
                )
        value_in_force(self)
        v3.VTextField(
            label="description",
            error_messages=("model_errors['param.' + pi] || []",),
            density="compact",
            variant="outlined",
            hide_details="auto",
            update_focused=send,
            classes="mt-1",
            **bound("p.description", "model_draft", _DIRTY),
        )
    add_button("Add a parameter", "model_draft.parameters", _NEW_PARAMETER, "model_draft", _DIRTY)


#: Something the flowsheet or a study names stops the save until it is edited.
_BLOCKED = "model_dialog_references.some(r => r.action === 'block')"

#: The report's sections: what each action means, its alert type and its class.
_REPORT = (
    ("block", "Edit these first: the edits would break them", "error"),
    ("drop", "Saving drops these, which are there only for a removed species", "info"),
    ("add", "Saving adds these, so an added particulate settles", "info"),
    ("warn", "Check these", "warning"),
)


def _references() -> None:
    """Where the flowsheet and its studies name a species the edits add or
    remove, by what saving does: what must be edited first, what it drops,
    and what to check."""
    html.Div(
        "Nothing in the flowsheet or its studies names the species added or removed.",
        v_if="model_dialog_species && !model_dialog_references.length",
        classes="mt-3 text-body-2 ak-dialog-no-references",
    )
    for action, heading, kind in _REPORT:
        which = f"model_dialog_references.filter(r => r.action === '{action}')"
        with v3.VAlert(
            v_if=f"{which}.length",
            type=kind,
            variant="tonal",
            density="compact",
            classes=f"mt-3 text-body-2 ak-dialog-{action}",
        ):
            html.Div(heading, classes="font-weight-medium mb-1")
            html.Div("{{ r.message }}", v_for=f"r in {which}", key="r.message")


def _model_dialog(self: Editor) -> None:
    with v3.VDialog(v_model=("model_dialog_open",), max_width=520, persistent=True):
        with v3.VCard(
            title=("model_dialog_new ? 'Save as a new model' : 'Save the model'",),
            max_height="85vh",
            classes="overflow-auto",
        ):
            with v3.VCardText():
                html.Div(
                    "{{ model_name }} is shipped with aquakin and is not changed. The edits "
                    "are saved as a new model of the project, which extends it.",
                    v_if="model_dialog_new",
                    classes="mb-3",
                )
                v3.VAlert(
                    "{{ model_dialog_warning }}",
                    v_if="model_dialog_warning",
                    type="warning",
                    variant="tonal",
                    density="compact",
                    classes="mb-3 ak-dialog-warning",
                )
                v3.VTextField(
                    v_if="model_dialog_new",
                    v_model=("model_new_name",),
                    label="name of the new model",
                    density="compact",
                    variant="outlined",
                    hide_details="auto",
                    error_messages=("model_dialog_error ? [model_dialog_error] : []",),
                    update_focused=(
                        f"if (!$event) {{ trigger("
                        f"'{self.server.trigger_name(self.plan_model_name)}', [model_new_name]); }}"
                    ),
                    classes="mb-2",
                )
                html.Div(
                    "These units use {{ model_name }} and will use the new model:",
                    v_if="model_dialog_new && model_dialog_units.length",
                )
                html.Div(
                    "These units use {{ model_name }}:",
                    v_if="!model_dialog_new && model_dialog_units.length",
                )
                html.Div(
                    "{{ u }}",
                    v_for="u in model_dialog_units",
                    key="u",
                    classes="text-mono ak-dialog-unit",
                )
                _references()
            with v3.VCardActions():
                v3.VSpacer()
                v3.VBtn(
                    "Cancel",
                    click=(self.answer_model_dialog, "['cancel']"),
                    variant="text",
                    classes="text-none",
                )
                v3.VBtn(
                    "{{ model_dialog_new ? 'Save new model' : 'Save' }}",
                    click=(self.answer_model_dialog, "['save', model_new_name]"),
                    disabled=(f"busy || (model_dialog_new && !model_new_name) || {_BLOCKED}",),
                    color="primary",
                    variant="flat",
                    classes="text-none",
                )
