"""The editor's page: the layout, toolbar, palette, side panel, unit form and
the dialogs about the flowsheet, built with trame and Vuetify.

Each builder is bound onto :class:`~aquakin_ui.app.Editor` as a method (``self``
is the editor); the Studies tab and the study dialogs are in
:mod:`aquakin_ui.study_page`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from trame.ui.vuetify3 import SinglePageWithDrawerLayout
from trame.widgets import client, html
from trame.widgets import vuetify3 as v3

from aquakin_ui.icons import APP_ICONS
from aquakin_ui.kept_names import kept_names_dialog
from aquakin_ui.repeated import add_button, bound, move_button, remove_button
from aquakin_ui.widget import Flowsheet as FlowsheetCanvas

if TYPE_CHECKING:
    from aquakin_ui.app import Editor


DRAG_TYPE = "application/x-aquakin-unit"

#: Where the page loads the application icon from (served from ``APP_ICONS``).
APP_ICON_URL = "__aquakin_app/aquakin.png"

#: The page's colours in each theme: deep water blue for the bar, teal for the
#: actions (``primary``), on surfaces with a faint blue cast. Vuetify works out
#: each ``on-`` colour (the text on it) for contrast.
VUETIFY_CONFIG = {
    "theme": {
        "themes": {
            "light": {
                "dark": False,
                "colors": {
                    "primary": "#0b7f7c",
                    "secondary": "#0e3b52",
                    "appbar": "#0e3b52",
                    "background": "#fbfdfe",
                    "surface": "#ffffff",
                },
            },
            "dark": {
                "dark": True,
                "colors": {
                    "primary": "#2cc2be",
                    "secondary": "#5fd3cf",
                    "appbar": "#071f2c",
                    "background": "#081620",
                    "surface": "#0b1e29",
                },
            },
        }
    }
}

PAGE_CSS = """
.ak-chart { display: block; font: 11px var(--ak-font); }
.ak-chart-title { font-size: 13px; font-weight: 500; fill: rgba(var(--v-theme-on-surface), .87); }
.ak-chart-axis { fill: rgba(var(--v-theme-on-surface), .62); }
.ak-chart-grid { stroke: rgba(var(--v-theme-on-surface), .12); stroke-width: 1; }
.ak-chart-line { fill: none; stroke: #2a78d6; stroke-width: 2; stroke-linejoin: round;
  stroke-linecap: round; }
.ak-chart-hit rect { fill: transparent; }
.ak-chart-hit line, .ak-chart-hit circle { opacity: 0; }
.ak-chart-hit line { stroke: rgba(var(--v-theme-on-surface), .35); stroke-width: 1; }
.ak-chart-hit circle { fill: #2a78d6; stroke: rgb(var(--v-theme-surface)); stroke-width: 2; }
.ak-chart-hit:hover line, .ak-chart-hit:hover circle { opacity: 1; }
.v-theme--dark .ak-chart-line { stroke: #3987e5; }
.v-theme--dark .ak-chart-hit circle { fill: #3987e5; }
.ak-chart-dot { fill: #eb6834; stroke: rgb(var(--v-theme-surface)); stroke-width: 2; }
.v-theme--dark .ak-chart-dot { fill: #d95926; }
.ak-chart-ref { stroke: rgba(var(--v-theme-on-surface), .55); stroke-width: 1; }
.ak-num { font-variant-numeric: tabular-nums; text-align: right !important; white-space: nowrap; }
.ak-charts { display: grid; gap: 16px; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); }
.ak-pal-item { cursor: grab; user-select: none; display: flex; align-items: center; gap: 10px;
  padding: 5px 10px; margin: 1px 8px; border-radius: 6px; font-size: 13px; }
.ak-pal-item:hover { background: rgba(127,127,127,.12); }
.ak-pal-icon { width: 20px; height: 20px; flex: none; display: inline-flex; }
.ak-pal-icon svg { width: 20px; height: 20px; }
.ak-sel-icon svg { width: 28px; height: 28px; }
.ak-pointer { font-family: var(--ak-mono); white-space: pre; overflow-x: auto; margin: 0; }
.ak-unit-status { height: 2.6em; line-height: 1.3em; overflow: hidden; display: -webkit-box;
  -webkit-box-orient: vertical; -webkit-line-clamp: 2; }
.ak-plant { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
/* A table wider than the dialog: a bar that is always drawn, a shadow at each edge
   it goes on beyond (covered at an end by the first two layers), its names kept. */
.ak-wide > .v-table__wrapper { overflow-x: auto; background:
  linear-gradient(to right, rgb(var(--v-theme-surface)) 40%, transparent) left / 40px 100%,
  linear-gradient(to left, rgb(var(--v-theme-surface)) 40%, transparent) right / 40px 100%,
  linear-gradient(to right, rgba(var(--v-theme-on-surface), .3), transparent) left / 14px 100%,
  linear-gradient(to left, rgba(var(--v-theme-on-surface), .3), transparent) right / 14px 100%;
  background-repeat: no-repeat; background-attachment: local, local, scroll, scroll; }
.ak-wide.v-table { background: transparent; }
.ak-wide > .v-table__wrapper::-webkit-scrollbar { height: 10px; }
.ak-wide > .v-table__wrapper::-webkit-scrollbar-thumb { border-radius: 5px;
  background: rgba(var(--v-theme-on-surface), .35); }
.ak-wide th:first-child, .ak-wide td:first-child { position: sticky; left: 0; z-index: 1;
  background: rgb(var(--v-theme-surface)); }
.ak-chart-span { fill: rgba(var(--v-theme-on-surface), .06); }
"""

#: The charts' series colours in order, ``(light, dark)``: the dataviz palette's
#: categorical slots (the first two as the line and the points above). The
#: worker's SVG marks a series in the ``i``-th with ``ak-chart-c<i>`` when that
#: is not its mark's own (a line's is the first, points' the second).
SERIES_COLOURS = (
    ("#2a78d6", "#3987e5"),
    ("#eb6834", "#d95926"),
    ("#00b894", "#00a888"),
    ("#f2a600", "#d28e05"),
    ("#ee7fac", "#e24d8b"),
    ("#008a17", "#0aac23"),
    ("#6a4ce2", "#9887ef"),
    ("#ec4647", "#eb6263"),
)


def _series_css() -> str:
    """Each series colour on a line, on points and on a hover dot, in both themes."""
    rules = []
    for i, (light, dark) in enumerate(SERIES_COLOURS):
        for theme, colour in (("", light), (".v-theme--dark ", dark)):
            rules.append(
                f"{theme}.ak-chart-line.ak-chart-c{i} {{ stroke: {colour}; }}\n"
                f"{theme}.ak-chart-dot.ak-chart-c{i}, {theme}.ak-chart-hit circle.ak-chart-c{i} "
                f"{{ fill: {colour}; }}\n"
            )
    return "".join(rules)


PAGE_CSS += _series_css()


def _build(self: Editor) -> None:
    # The form's rows are edited in the browser and sent whole on Apply, so the
    # page's own changes to them (a composition's entries redrawn) are not sent
    # back: Python's last rows stay what a redraw is compared with, so an
    # unchanged background redraw still leaves the typing alone.
    self.state.client_only("sel_rows")
    self.state.client_only("model_draft")  # the same, for the model panel's draft
    self.state.client_only("pal_q")  # the palette's search filters in the page alone
    self.server.enable_module({"serve": {"__aquakin_app": str(APP_ICONS)}})
    with SinglePageWithDrawerLayout(
        self.server, theme=("dark ? 'dark' : 'light'",), vuetify_config=VUETIFY_CONFIG
    ) as layout:
        layout.title.set_text("")
        layout.title.style = "min-width: 200px;"  # in a narrow window the file's field shrinks
        with layout.title:
            with html.Div(classes="ak-brand"):
                html.Img(src=APP_ICON_URL, alt="")
                html.Span("aquakin")
                html.Span("/", classes="ak-sep")
                html.Span("{{ plant_name }}", classes="ak-plant", title=("plant_name",))
        layout.footer.hide()
        self._toolbar(layout)
        self._palette(layout)
        with layout.content:
            with html.Div(style="display: flex; height: calc(100vh - 64px);"):
                with html.Div(style="flex: 1; position: relative;"):
                    FlowsheetCanvas(
                        nodes=("nodes",),
                        edges=("edges",),
                        icons=("icons",),
                        drag_type=DRAG_TYPE,
                        fit_key=("fit_key",),
                        connect=(self.on_connect, "[$event]"),
                        move=(self.on_move, "[$event]"),
                        remove=(self.on_remove, "[$event]"),
                        dropped=(self.on_dropped, "[$event]"),
                        select=(self.on_select, "[$event, sel_dirty ? sel_rows : null]"),
                        style="position: absolute; inset: 0;",
                    )
                self._side_panel()
            self._confirm_dialog()
            kept_names_dialog(self)
            self._study_dialog()
            self._study_settings_dialog()
            self._results_dialog()
            self._project_dialog()
            self._unsaved_dialog()
            self._model_dialog()
            v3.VSnackbar(
                "{{ message }}",
                v_model=("show_message",),
                timeout=4000,
                color=("message_colour",),
            )


#: Sets ``in_window`` once pywebview has given the page its ``window.Dialogs``
#: (it may do so before or after the page mounts); never in a browser tab.
WATCH_WINDOW = (
    "if (window.pywebview) { in_window = true; } "
    "else { window.addEventListener('pywebviewready', () => { in_window = true; }); }"
)


def _through_dialog(self: Editor, purpose: str, handler, when: str) -> str:
    """A toolbar button's click: when ``when`` holds, ask the window's
    ``purpose`` dialog for a path and call ``handler`` with it (nothing when the
    user cancels); otherwise call ``handler`` with the typed path, as before.
    Either way the unit form's unapplied edits go along."""
    name = self.server.trigger_name(handler)
    pending = "sel_dirty ? sel_rows : null"
    return (
        f"if ({when}) {{ window.pywebview.api.choose_file('{purpose}', spec_path || '')"
        f".then((path) => {{ if (path) trigger('{name}', [{pending}, path]); }}); }} "
        f"else {{ trigger('{name}', [{pending}]); }}"
    )


def _toolbar(self: Editor, layout) -> None:
    layout.toolbar.color = "appbar"
    layout.toolbar.flat = True
    layout.toolbar.classes = "ak-appbar"
    with layout.toolbar:  # the title takes the room left over, for the plant's name
        v3.VTextField(
            v_model=("spec_path",),
            placeholder="path/to/flowsheet.yaml",
            title="The flowsheet's file: Open reads it, Save writes it",
            density="compact",
            variant="outlined",
            hide_details=True,
            prepend_inner_icon="mdi-file-outline",
            style="max-width: 300px;",
            classes="ml-3 mr-2",
        )
        v3.VBtn(
            icon="mdi-undo",
            click=self.undo,
            disabled=("!can_undo",),
            variant="text",
            title="Undo the last edit of the flowsheet",
            classes="mr-1",
        )
        # In the application window, Open and Save ask the computer's own file
        # dialogs (window.Dialogs) for the path; in a browser tab it is typed.
        client.ClientTriggers(mounted=WATCH_WINDOW)
        v3.VBtn(
            "New project",
            prepend_icon="mdi-folder-plus-outline",
            click=(self.new_project_dialog, "[sel_dirty ? sel_rows : null]"),
            disabled=("busy",),
            variant="text",
            classes="mr-1 text-none",
            title="Start a project from a benchmark plant that runs at once",
        )
        v3.VBtn(
            "Open",
            click=_through_dialog(self, "open", self.request_open, "in_window"),
            disabled=("busy",),
            variant="tonal",
            classes="mr-1 text-none",
        )
        v3.VBtn(
            "Save",
            click=_through_dialog(self, "save", self.save_button, "in_window && !spec_path"),
            loading=("busy",),
            disabled=("busy",),
            variant="tonal",
            classes="mr-1 text-none",
        )
        v3.VBtn(
            icon="mdi-content-save-edit-outline",
            v_if="in_window",
            click=_through_dialog(self, "save", self.save_button, "true"),
            disabled=("busy",),
            variant="text",
            title="Save as: choose where to keep the flowsheet",
            classes="mr-2",
        )
        v3.VBtn(
            "Simulate",
            prepend_icon="mdi-play",
            click=(self.simulate, "[sel_dirty ? sel_rows : null]"),
            loading=("simulating",),
            disabled=("busy",),
            color="primary",
            variant="flat",
            classes="mr-4 text-none",
            title="Run the flowsheet's simulation study and show what leaves the plant",
        )
        v3.VChip(
            "{{ nodes.length }} units · {{ edges.length }} connections · {{ n_recycles }} recycles",
            size="small",
            variant="tonal",
            classes="mr-2",
        )
        v3.VBtn(icon="mdi-theme-light-dark", click="dark = !dark", variant="text")


#: Whether palette entry ``k`` matches the search text (all of them when empty).
_PAL_MATCH = "!pal_q || k.label.toLowerCase().includes(pal_q.toLowerCase())"


def _palette(self: Editor, layout) -> None:
    with layout.drawer as drawer:
        drawer.width = 250
        client.Style(PAGE_CSS)
        html.Div(
            "Drag a unit onto the canvas",
            classes="text-caption text-medium-emphasis px-4 pt-3 pb-1",
        )
        v3.VTextField(
            v_model=("pal_q",),
            placeholder="Find a unit",
            prepend_inner_icon="mdi-magnify",
            density="compact",
            variant="outlined",
            hide_details=True,
            clearable=True,
            classes="mx-3 mt-1 mb-1",
        )
        with html.Div(
            v_for="group in palette",
            key="group.category",
            v_show=f"group.kinds.some(k => {_PAL_MATCH})",
            classes="pb-1",
        ):
            html.Div("{{ group.category }}", classes="ak-pal-head")
            with html.Div(
                v_for="k in group.kinds",
                key="k.kind",
                v_show=_PAL_MATCH,
                classes="ak-pal-item",
                draggable="true",
                title=("k.summary",),
                __events=["dragstart"],
                dragstart=f"$event.dataTransfer.setData('{DRAG_TYPE}', k.kind); "
                "$event.dataTransfer.effectAllowed = 'copy'",
            ):
                html.Span(v_html="k.icon", classes="ak-pal-icon", style=("{ color: k.colour }",))
                html.Span("{{ k.label }}")
                html.Span(
                    "Python",
                    v_if="k.python",
                    classes="text-caption text-medium-emphasis ms-auto",
                    title="Some of its settings can only be set from Python",
                )


def _side_panel(self: Editor) -> None:
    with v3.VSheet(width=340, border="s", style="overflow: auto; flex: none;"):
        with v3.VTabs(v_model=("panel",), density="compact", grow=True, color="primary"):
            # Vuetify's 16 px padding and letter spacing overflow the panel's
            # width with five tabs, hiding the last behind scroll arrows.
            tab = dict(classes="text-none px-2", min_width=0, style="letter-spacing: normal")
            v3.VTab("{{ selected ? 'Unit' : 'Plant' }}", value="properties", **tab)
            v3.VTab("Checks ({{ errors.length }})", value="checks", **tab)
            v3.VTab("Studies", value="studies", **tab)
            v3.VTab("Model", value="model", **tab)
            v3.VTab("Spec", value="spec", **tab)
        with v3.VWindow(v_model=("panel",)):
            with v3.VWindowItem(value="studies", classes="pa-3"):
                self._studies_panel()
            with v3.VWindowItem(value="properties", classes="pa-3"):
                self._unit_form()
            with v3.VWindowItem(value="model", classes="pa-3"):
                self._model_panel()
            with v3.VWindowItem(value="checks", classes="pa-3"):
                html.Div("Errors", classes="text-overline")
                with html.Div(v_if="checking", classes="d-flex align-center ga-2 mb-2"):
                    v3.VProgressCircular(indeterminate=True, size=16, width=2)
                    html.Span("aquakin is checking the flowsheet…", classes="text-body-2")
                html.Div(
                    "None: aquakin built every unit and the plant.",
                    v_if="!checking && checked && !errors.length",
                    classes="text-body-2 mb-2",
                )
                with v3.VList(density="compact", v_if="errors.length"):
                    v3.VListItem(
                        v_for="c in errors",
                        key="c",
                        subtitle=("c",),
                        prepend_icon="mdi-alert-circle-outline",
                        base_color="error",
                        lines="three",
                    )
                with html.Div(v_if="check_warnings.length"):
                    html.Div("Warnings", classes="text-overline mt-2")
                    with v3.VList(density="compact"):
                        v3.VListItem(
                            v_for="w in check_warnings",
                            key="w",
                            subtitle=("w",),
                            prepend_icon="mdi-alert-outline",
                            base_color="warning",
                            lines="three",
                        )
                html.Div("Product streams (unconnected outputs)", classes="text-overline mt-2")
                with v3.VList(density="compact"):
                    v3.VListItem(
                        v_for="p in products",
                        key="p",
                        title=("p",),
                        prepend_icon="mdi-arrow-right-bold-outline",
                    )
            with v3.VWindowItem(value="spec", classes="pa-3"):
                html.Div("The spec as it will be saved", classes="text-caption mb-1")
                html.Pre(
                    "{{ spec_text }}",
                    style="font-size: 11px; white-space: pre; overflow-x: auto;",
                )


def _unsaved_dialog(self: Editor) -> None:
    with v3.VDialog(v_model=("unsaved_open",), max_width=520, persistent=True):
        with v3.VCard(title="Unsaved edits"):
            v3.VCardText("{{ unsaved_text }}")
            with v3.VCardActions(classes="flex-wrap ga-1"):
                v3.VSpacer()
                v3.VBtn(
                    "Cancel",
                    click=(self.answer_unsaved, "['cancel']"),
                    variant="text",
                    classes="text-none",
                )
                v3.VBtn(
                    "Discard edits",
                    click=(self.answer_unsaved, "['discard']"),
                    color="error",
                    variant="tonal",
                    classes="text-none",
                )
                v3.VBtn(
                    "Save first",
                    v_if="unsaved_can_save",
                    click=(self.answer_unsaved, "['save']"),
                    color="primary",
                    variant="flat",
                    classes="text-none",
                )


#: The New project dialog's Choose button: the window's folder dialog, starting
#: from the folder typed so far, fills the field (nothing when cancelled).
CHOOSE_FOLDER = (
    "window.pywebview.api.choose_file('folder', project_folder || '')"
    ".then((path) => { if (path) project_folder = path; })"
)


def _project_dialog(self: Editor) -> None:
    """New project: a template and the folder to copy it into. The worker's
    refusal (a folder holding the template's files) shows above the buttons."""
    with v3.VDialog(v_model=("project_open",), max_width=560):
        with v3.VCard(title="New project"):
            with v3.VCardText():
                html.Div(
                    "Start from a benchmark plant: its flowsheet, the model files it "
                    "reads and its studies are copied into the folder, ready to run "
                    "and to change into your own plant.",
                    classes="text-body-2 mb-3",
                )
                with v3.VRadioGroup(
                    v_model=("project_template",), hide_details=True, classes="mb-3"
                ):
                    v3.VRadio(
                        v_for="t in project_templates",
                        key="t.name",
                        value=("t.name",),
                        label=("t.title + ' — ' + t.subtitle",),
                    )
                with html.Div(classes="d-flex ga-2"):
                    v3.VTextField(
                        v_model=("project_folder",),
                        label="Project folder",
                        placeholder="path/to/my-plant",
                        density="compact",
                        variant="outlined",
                        hide_details=True,
                        prepend_inner_icon="mdi-folder-outline",
                    )
                    v3.VBtn(
                        "Choose…",
                        v_if="in_window",
                        click=CHOOSE_FOLDER,
                        variant="tonal",
                        classes="text-none",
                    )
                html.Div(
                    "{{ project_error }}",
                    v_if="project_error",
                    classes="text-error text-body-2 mt-3",
                )
            with v3.VCardActions():
                v3.VSpacer()
                v3.VBtn("Cancel", click="project_open = false", variant="text", classes="text-none")
                v3.VBtn(
                    "Create",
                    click=(self.create_project, "[project_template, project_folder]"),
                    disabled=("busy",),
                    color="primary",
                    variant="flat",
                    classes="text-none",
                )


def _confirm_dialog(self: Editor) -> None:
    with v3.VDialog(v_model=("confirm_open",), max_width=480, persistent=True):
        with v3.VCard(title="Remove connections?"):
            with v3.VCardText():
                html.Div(
                    "These settings remove ports that are connected. Applying them "
                    "removes these connections:",
                    classes="mb-2",
                )
                html.Div("{{ c }}", v_for="c in confirm_lines", key="c", classes="text-mono")
            with v3.VCardActions():
                v3.VSpacer()
                v3.VBtn("Cancel", click=self.cancel_apply, variant="text")
                v3.VBtn(
                    "Apply and remove",
                    click=self.confirm_apply,
                    color="error",
                    variant="flat",
                )


def _apply_button(self: Editor) -> None:
    """Apply: sends the form's rows, its first marked waiting until they come back."""
    v3.VBtn(
        "{{ sel_dirty ? 'Apply changes' : 'Apply' }}",
        click=(
            "if (sel_rows.length) { sel_rows[0].waiting = true; sel_rows = [...sel_rows] } "
            f"trigger('{self.server.trigger_name(self.apply_form)}', [sel_rows])"
        ),
        color="primary",
        block=True,
        variant=("sel_dirty ? 'flat' : 'tonal'",),
        classes="mb-3 text-none",
    )


def _unit_status() -> None:
    """The lines under Apply. Their height never changes, so typing, Apply and a
    check's answer do not move the fields below between press and release: the
    hint is always shown, and aquakin's verdict on the unit's applied settings
    takes two lines (a longer message is cut short there; the Checks tab and
    the tooltip have it whole)."""
    html.Div(
        "Changes apply with Apply, or when you select another unit.",
        classes="text-caption text-medium-emphasis mb-1",
    )
    html.Div(
        "{{ sel_check === 'error' ? sel_error : sel_check === 'ok' "
        "? 'aquakin builds this unit.' : 'Checking this unit…' }}",
        title=("sel_check === 'error' ? sel_error : ''",),
        classes=(
            "'ak-unit-status text-caption mb-2 ' + (sel_check === 'error' ? 'text-error' "
            ": 'text-medium-emphasis')",
        ),
    )


def _form_rows(self: Editor, advanced: bool) -> None:
    """The form's rows, either those always shown or the ``advanced`` ones.

    Each loop runs over every row so that ``i`` stays the row's index in
    ``sel_rows`` (a choice that redraws the form sends it)."""
    shown = "row.advanced" if advanced else "!row.advanced"
    with html.Div(v_for="(row, i) in sel_rows", key="row.key"):
        with html.Template(v_if=shown):
            common = dict(
                label=("row.label",),
                hide_details="auto",
                update_focused="if ($event) { focus_label = row.label; focus_help = row.hint }",
                placeholder=("row.placeholder",),
                persistent_placeholder=True,
                density="compact",
                variant="outlined",
                classes="mb-2",
            )
            v3.VSelect(
                v_if="row.widget === 'select' && row.reshape",
                items=("row.items",),
                model_value=("row.value",),
                update_modelValue=(
                    "row.waiting = true; sel_rows = [...sel_rows]; "
                    f"trigger('{self.server.trigger_name(self.reshape_form)}', "
                    "[sel_rows, i, $event])"
                ),
                **common,
            )
            v3.VSelect(
                v_else_if="row.widget === 'select'",
                items=("row.items",),
                v_model="row.value",
                update_modelValue="sel_dirty = true",
                **common,
            )
            v3.VSelect(
                v_else_if="row.widget === 'multi'",
                items=("row.items",),
                multiple=True,
                chips=True,
                closable_chips=True,
                v_model="row.value",
                update_modelValue="sel_dirty = true",
                **common,
            )
            # A name typed or picked from the suggestions (a stream's name).
            v3.VCombobox(
                v_else_if="row.widget === 'combo'",
                items=("row.items",),
                v_model="row.value",
                update_modelValue="sel_dirty = true",
                error_messages=("sel_errors[row.key] || []",),
                clearable=True,
                **common,
            )
            _mapping_inputs(common)
            _species_table_input()
            _records_input()
            v3.VTextField(
                v_else_if="row.widget === 'readonly'",
                disabled=True,
                model_value=("row.value",),
                **common,
            )
            v3.VTextField(
                v_else=True,
                v_model="row.value",
                update_modelValue="sel_dirty = true",
                suffix=("row.suffix",),
                error_messages=("sel_errors[row.key] || []",),
                **common,
            )
            # Units on another model are moved to this one in one step: units
            # wired together must share a model, and the form edits one unit.
            v3.VBtn(
                "Use {{ row.value }} for the {{ o.count }} "
                "{{ o.count === 1 ? 'unit' : 'units' }} on {{ o.model }}",
                v_for="o in row.others || []",
                key="o.model",
                click=(
                    f"trigger('{self.server.trigger_name(self.use_model)}', "
                    "[o.model, row.value, sel_dirty ? sel_rows : null])"
                ),
                variant="text",
                density="compact",
                size="small",
                prepend_icon="mdi-swap-horizontal",
                classes="text-none mb-2 mt-n1",
            )


def _plant_settings(self: Editor) -> None:
    """The plant settings panel (``plant_form.py``), while no unit is selected:
    a choice applies when picked, a number when its field loses focus or Enter
    is pressed."""
    html.Div("Plant settings", classes="text-subtitle-1 font-weight-medium mb-1")
    html.Div(
        "Settings of the whole plant; an empty field keeps the default. Select a unit to edit it.",
        classes="text-caption text-medium-emphasis mb-3",
    )
    apply = self.server.trigger_name(self.set_plant_option)
    with html.Div(v_for="row in plant_rows", key="row.key"):
        common = dict(
            label=("row.label",),
            hide_details="auto",
            update_focused="if ($event) { focus_label = row.label; focus_help = row.hint }",
            placeholder=("row.placeholder",),
            persistent_placeholder=True,
            error_messages=("plant_errors[row.key] || []",),
            density="compact",
            variant="outlined",
            classes="mb-2",
        )
        v3.VSelect(
            v_if="row.widget === 'select'",
            items=("row.items",),
            model_value=("row.value",),
            update_modelValue=f"trigger('{apply}', [row.key, $event])",
            **common,
        )
        v3.VTextField(
            v_else=True,
            v_model="row.value",
            change=f"trigger('{apply}', [row.key, row.value])",
            **common,
        )


def _unit_form(self: Editor) -> None:
    with html.Div(v_if="!selected"):
        _plant_settings(self)
    with html.Div(v_else=True):
        with html.Div(classes="ak-sel-head", style=("{ '--ak-accent': sel_colour }",)):
            with html.Div(classes="d-flex align-center ga-2 mb-1"):
                html.Span(v_html="sel_icon", classes="ak-sel-icon d-inline-flex")
                html.Div("{{ sel_kind }}", classes="text-subtitle-1 font-weight-medium")
            html.Div("{{ sel_summary }}", classes="text-caption text-medium-emphasis")
        # Apply, and a choice that redraws the form, mark a row "waiting" until
        # Python's rows replace them: anything entered meanwhile would be
        # overwritten, so the form takes no input until then.
        with html.Div(
            raw_attrs=[f':inert="{_WAITING}"'], style=(f"{_WAITING} ? 'opacity: 0.6' : ''",)
        ):
            _apply_button(self)
            _unit_status()
            _form_rows(self, advanced=False)
            with v3.VExpansionPanels(
                v_if="sel_rows.some(r => r.advanced)", variant="accordion", classes="mb-2"
            ):
                with v3.VExpansionPanel(elevation=0, classes="border"):
                    v3.VExpansionPanelTitle(
                        "More settings"
                        "{{ sel_rows.some(r => r.advanced && sel_errors[r.key])"
                        " ? ' (a field here needs attention)' : '' }}",
                        classes="text-body-2",
                    )
                    with v3.VExpansionPanelText():
                        _form_rows(self, advanced=True)
    with v3.VSheet(v_if="focus_help", rounded=True, border=True, classes="pa-2 mt-1 text-caption"):
        html.Div("{{ focus_label }}", classes="font-weight-medium mb-1")
        html.Div("{{ focus_help }}", classes="text-medium-emphasis")


#: A form row changed in the browser: Apply turns "Apply changes".
_DIRTY = "sel_dirty = true"

#: A choice that redraws the form is on its way to Python (see ``reshape_form``).
_WAITING = "sel_rows.some(r => r.waiting)"


def _mapping_inputs(common: dict) -> None:
    """A composition (``row.value``, entries of a species and its concentration),
    each species chosen from ``row.items``; and a ``named`` row (a mapping of
    name to number), each name typed."""
    _pairs_input(common, "composition", "species", "concentration", "Add a species")
    _pairs_input(common, "named", "name", "value", "Add a value")


def _pairs_input(common: dict, widget: str, key: str, value_label: str, add: str) -> None:
    """Rows of ``row.value`` entries, each a ``key`` and a number, for the rows
    whose widget is ``widget``; a species is chosen from ``row.items``, any
    other key typed."""
    with html.Div(v_else_if=f"row.widget === '{widget}'", classes=f"ak-{widget} mb-2"):
        html.Div("{{ row.label }}", classes="text-caption text-medium-emphasis mb-1")
        compact = {k: v for k, v in common.items() if k not in ("label", "placeholder", "classes")}
        with html.Div(v_for="(e, ei) in row.value", key="ei", classes="d-flex ga-1 mb-1"):
            name = v3.VSelect if key == "species" else v3.VTextField
            name(
                **bound(f"e.{key}", "sel_rows", _DIRTY),
                **({"items": ("row.items",)} if key == "species" else {}),
                label=key,
                style="flex: 0 0 104px;",
                **compact,
            )
            v3.VTextField(
                **bound("e.value", "sel_rows", _DIRTY),
                label=value_label,
                suffix=("(row.units || {})[e.species] || ''",),
                **compact,
            )
            remove_button("row.value", "ei", "sel_rows", _DIRTY)
        html.Div(
            "{{ sel_errors[row.key] }}",
            v_if="sel_errors[row.key]",
            classes="text-caption text-error mb-1",
        )
        add_button(add, "row.value", f"{{{key}: '', value: ''}}", "sel_rows", _DIRTY)


#: A species table longer than this gets a box that narrows it by name.
_FILTER_FROM = 12


def _species_table_input() -> None:
    """A value per species (``row.value``, an entry for every species of the
    unit's model, its unit from ``row.units``): a field each, labelled with the
    species, an empty one leaving the species out. Focusing one shows the
    species' description; a long table can be narrowed by name."""
    with html.Div(v_else_if="row.widget === 'species_table'", classes="ak-species-table mb-2"):
        html.Div("{{ row.label }}", classes="text-caption text-medium-emphasis mb-1")
        html.Div(
            "One value per species of the model; an empty one leaves that species out.",
            classes="text-caption text-medium-emphasis mb-1",
        )
        v3.VTextField(
            v_if=f"row.value.length > {_FILTER_FROM}",
            **bound("row.filter", "sel_rows"),
            placeholder="Filter species",
            prepend_inner_icon="mdi-magnify",
            clearable=True,
            density="compact",
            variant="outlined",
            hide_details=True,
            classes="mb-1",
        )
        with html.Div(v_for="(e, ei) in row.value", key="e.species"):
            v3.VTextField(
                v_show=(
                    "!row.filter || e.species.toLowerCase().includes(row.filter.toLowerCase())"
                ),
                **bound("e.value", "sel_rows", _DIRTY),
                label=("e.species",),
                suffix=("(row.units || {})[e.species] || ''",),
                update_focused=(
                    "if ($event) { focus_label = row.label + ': ' + e.species; "
                    "focus_help = [(row.descriptions || {})[e.species], row.hint]"
                    ".filter(Boolean).join('. ') }"
                ),
                placeholder="not set",
                density="compact",
                variant="outlined",
                hide_details=True,
                classes="mb-1",
            )
        html.Div(
            "{{ sel_errors[row.key] }}",
            v_if="sel_errors[row.key]",
            classes="text-caption text-error mb-1",
        )


def _records_input() -> None:
    """A table of records (``row.value``, an SBR's phases): one card per record
    with a widget per field of ``row.fields``, moved up or down or removed by
    its buttons; a box for each true / false field."""
    field = dict(
        density="compact",
        variant="outlined",
        hide_details=True,
        update_focused="if ($event) { focus_label = f.name; focus_help = f.help }",
    )
    with html.Div(v_else_if="row.widget === 'records'", classes="ak-records mb-2"):
        html.Div("{{ row.label }}", classes="text-caption text-medium-emphasis mb-1")
        with v3.VSheet(
            v_for="(e, ei) in row.value", key="ei", border=True, rounded=True, classes="pa-2 mb-2"
        ):
            with html.Div(classes="d-flex flex-wrap ga-1"):
                with html.Template(v_for="f in row.fields", key="f.name"):
                    v3.VCheckbox(
                        v_if="f.type === 'boolean' && !f.optional",
                        **bound("e[f.name]", "sel_rows", _DIRTY),
                        label=("f.name",),
                        density="compact",
                        hide_details=True,
                        style="flex: 0 0 31%;",
                    )
                    v3.VSelect(
                        v_else_if="f.type === 'boolean'",
                        **bound("e[f.name]", "sel_rows", _DIRTY),
                        items=("row.items",),
                        label=("f.label",),
                        style="flex: 0 0 48%;",
                        **field,
                    )
                    v3.VTextField(
                        v_else=True,
                        **bound("e[f.name]", "sel_rows", _DIRTY),
                        label=("f.label",),
                        placeholder=("f.placeholder",),
                        persistent_placeholder=True,
                        suffix=("f.suffix",),
                        style="flex: 0 0 48%;",
                        **field,
                    )
            with html.Div(classes="d-flex justify-end"):
                move_button("row.value", "ei", -1, "sel_rows", _DIRTY)
                move_button("row.value", "ei", 1, "sel_rows", _DIRTY)
                remove_button("row.value", "ei", "sel_rows", _DIRTY)
        html.Div(
            "{{ sel_errors[row.key] }}",
            v_if="sel_errors[row.key]",
            classes="text-caption text-error mb-1",
        )
        add_button("Add a {{ row.item }}", "row.value", "{...row.blank}", "sel_rows", _DIRTY)
