---
paths:
  - "aquakin_ui/**"
  - "tests/ui/**"
  - "tests/browser/**"
  - "ui-widget/**"
---

# Rules — `aquakin_ui/` (the flowsheet editor, `aquakin-ui`)

A local trame + Vuetify editor (`ui` extra; `aquakin_ui.__main__:main`), shown in
a pywebview window of its own (`window.py`) or, with `--browser`, a browser tab: palette,
Vue Flow canvas, a unit form generated from aquakin's unit catalogue, aquakin's
checks, and Open / Save of flowsheet specs (`.claude/rules/plant-spec.md`).

## ⚠️ The independence rule (binding, mechanically checked)

**`aquakin_ui` imports neither `aquakin` nor `jax`, anywhere in a file (a
function-level import counts); `aquakin` never imports `aquakin_ui`.** Everything
about units, models and plants comes from one long-lived `python -m aquakin
serve` worker (`aquakin/__main__.py`, client `aquakin_ui/worker.py`), so the page
starts without JAX. `tests/ui/test_independence.py` pins it, finding every module
itself. Tests may import aquakin to build expected values.

## Types (pyright, mechanically checked)

`aquakin_ui` must stay at 0 errors under basic-mode pyright. Fix a type where the
value comes from (narrow a `None` on that path, pass a known value down, correct
a wrong annotation). An `assert` narrows only an invariant a reader can check on
the spot; a `None` a page event or a missing file can produce is handled and
tested, not asserted away.

## Structure

| module | what an edit must not get wrong |
|---|---|
| `worker.py`, `catalog.py` | the only worker client; the catalogue as plain data (ports without a round trip) |
| `document.py` | **pure** (no page, no worker); units keyed by stable id (the plant's unit name), labels display only; `from_spec` refuses a kind the catalogue lacks (it would break every redraw) |
| `forms.py` | **pure**; lists no setting, type or choice: every row follows from the catalogue. **Numbers are shown exactly** (`_float_text`): Apply reads every field back, so a rounded display changes values nobody edited. The aeration value is read only in the mode the form was drawn with; a unit's conditions are kept when its model could not be described; read-only settings and unshown aeration fields survive read-back. An unreadable field raises `FieldError` with its row key. Each row's `suffix` is the unit its help names, flows and times on the plant's clock (an influent's own clock, `units.t` then `time_unit`, and a value with a `units` entry in that unit: the spec reads it there). A choice that redraws the form carries `reshape` (the page reads the flag, never a key). A `choice` setting is a select, with `reshape` when another setting's `when` names it; a setting whose `when` does not hold (an SBR's holding volume without a storage feed) is not drawn and reads back unset, so switching mode does not leave it behind. A reagent is three rows (`reagent.model`, `.label`, `.composition`, its species from the reagent's own model); all empty reads back as unset. A `records` setting (an SBR's phases) is one `records` row whose fields come from the catalogue's `fields` (a box for a true / false field, a default / true / false choice for an optional one); every box and choice is read back, an empty text field is left out, an entry left blank is skipped, and an error names the entry and field. A `tagged` setting (the settling model) is a `<name>.kind` choice that redraws the form and a row per argument of that kind; switching kind keeps the arguments both take; a true / false one is a select like any boolean setting's (`_boolean_row`), and `_parse` refuses any other word. A `number_map` (constants, settling parameters) is one `named` row of `{name, value}` entries; a `kla_signal` aeration's value is a signal's name, required except just after switching to that mode. A `scheduled_species_values` setting (an influent's composition) is one `species_table` row with an entry for every species of the unit's model, in its order, plus any stored species the model lacks (kept, not dropped unseen); empty entries read back left out, each value through `_scheduled`; with no model description it is a text field of `name: value` entries. Each output port has a `stream.<port>` name row (a `combo` suggesting the catalogue's `stream_roles`, never a list of its own); `stream_names` refuses a name another stream has, since `streams:` maps one name to one endpoint, and `Flowsheet.name_streams` applies them. `read_plant_option` refuses a clock change on a flowsheet with units: every flow, rate and time is stored per the clock, so changing it would silently rescale them (expressions and tables cannot be converted) |
| `icons.py` | the only per-kind presentation table; an unlisted kind gets the tank icon |
| `study_form.py` | **pure**; lists no setting of its own (all from the worker's `study_form`); a sensor set's settings the dialog does not edit ride through the draft (`kept`); a list entry `1,5` is refused as ambiguous, never read as two numbers; settings are kept by name, so a repeated name or a half-filled row is refused by name (`_once`, `_named_rows`), never dropped |
| `results.py` | **pure**; tables only: **the editor draws no chart**. Every chart is SVG the worker's `study_charts` drew (`aquakin/core/charts/`), shown as it is; a chart change goes there, never here. One channel per chart, never two y-axes; the SVG's classes are styled by `PAGE_CSS` (`SERIES_COLOURS`, the dataviz palette in both themes, and the hover); `analysis_view` raises on a kind `ANALYSIS_VIEWS` lacks. A steady table's row names the one unit its streams give a channel; where they differ, the row names none and each value carries its own stream's (`_steady_row`). A stream's value goes through `amount` with its unit (below `negligible(unit)` it is `≈ 0`: 1e-9 in a mass unit, scaled for a molar one), a parameter or statistic through `fmt`, which keeps every value |
| `settings.py` | the user's preferences file (`AQUAKIN_UI_CONFIG` overrides); `tests/ui/conftest.py` points it at a temporary file, so a test never touches the user's |
| `process.py`, `jobs.py` | starting / discarding child processes (below); `StudyRun`, one `aquakin study run --json` process per run |
| `app.py` | `Editor`: state, drawing, undo (whatever replaces `doc` calls `_remember` first, or clears the history as Open does), canvas events, the unit form, and the binding of every function below; do not grow it |
| `checks.py`, `spec_view.py`, `files.py`, `projects.py`, `studies.py`, `disk.py`, `page.py`, `study_page.py`, `unit_form.py`, `plant_form.py`, `model_panel.py`, `model_page.py`, `parameter_sets.py`, `kept_names.py` (the names a change of model keeps for something else, by aquakin's `kept_species`) | bound `Editor` concerns: checks; the Spec tab; Open / Save; New project; studies; following the project folder as other programs change it; the page; the Studies tab; the unit form's redrawing choices and resending its rows; the plant settings panel (the flowsheet's `options:`, each applied as it is changed, its rows from the catalogue's `plant_options`); the Model tab and its page; the published parameter set the flowsheet loads the model with (an edit of the flowsheet made at once, never part of the draft) |
| `model_form.py` | **pure**; the model panel's draft and the edit set it makes (only what changed, every value as typed: nothing here reads an expression or a number) |
| `repeated.py` | the one implementation of lists of records edited on the page (`bound`, `redraw`, `add_button`, `move_button`, `remove_button`), shared by the study dialog and the unit form (composition, named numbers, phase table) |
| `window.py`, `launcher.py`, `access.py` | the application window, the launchers, and who may use the server (the launch's secret, the `Host` / `Origin` check): `.claude/rules/ui-desktop.md` |
| `widget/` | the built Vue Flow bundle, committed; source in `ui-widget/` |

**`Editor` is split by concern, bound like `Plant`'s modules.** Each module holds
plain functions whose first parameter is `self: Editor` (imported under
`TYPE_CHECKING`), and `app.py` binds each under its method name (`run_study =
studies.run_study`), so callers, page events and tests see one `Editor`. Put new
behaviour in its concern's module and bind it. Do not use mixins (pyright rejects
a mixin method typed `self: Editor`). A builder that never touches the editor is a
plain function called directly (`_table`), not bound. Annotate in
`Editor.__init__` every attribute a moved function assigns, or pyright infers it
from the `None` there alone. `_worker_study` stays in `app.py` (the one call naming
its command by variable; `tests/ui/test_protocol.py` pins where it is).

New icons (`icons/*.svg`) keep to `icons/README.md`: 24-unit viewBox,
`currentColor` strokes, one shared vocabulary.

## Child processes (`start_piped` / `Piped.close`)

- **Start every child process through `process.start_piped`**, never another
  `Popen`: piped text stdin / stdout, stdout on a reader thread it keeps, stderr
  to its own `mkstemp` log (two processes never share one), a new session (on
  Windows a process group and `CREATE_NO_WINDOW`: a shortcut starts the editor
  through `pythonw.exe`, which has no console for a child to share).
- **Discard every child through `Piped.close`, on every path that lets go of it**
  (stop, replacement, timeout, exit, a finished run): it kills, reaps, then joins
  the reader and closes stdout (closing a pipe another thread reads can block).
  Never reap or close pipes by hand; a `kill` that only ends a run
  (`StudyRun.cancel`) is fine. `tests/ui/test_processes.py` fails on a leak.

## The worker protocol (pinned by `tests/ui/test_protocol.py`)

The two sides share no import, so what they must agree on is pinned by a test
that imports both. Keep it that way rather than copying knowledge across:

- **Every command name the editor sends** (`worker.request("...")`,
  `_worker_study("...")`, always a literal) is one of `_handlers()` in
  `aquakin/__main__.py`. Add a new command there first.
- **A refusal is `{"error": message, "type": class name}`**
  (`aquakin.plant.errors.error_reply`; also `check_unit` / `check_spec` results
  and a run's `error` event). `WorkerError` carries the message as its text and
  `.type`. Show the message as it stands; never parse a class name out of text,
  and never show exception class names on the page.
- **Study state and paths come from the worker** (`list_studies`: `path`,
  `state`, `has_results`, `flowsheet`; `study_results` and a run's `done` event:
  `has_results`, `reasons`). Decide "has results" from `has_results`, never from
  a state's name. Never rebuild `studies/<name>/study.yaml` or
  `../../flowsheet.yaml` here: send a new study's `flowsheet:` as the spec's
  absolute path and aquakin stores it relative. `STATE_COLOURS` (`study_page.py`)
  is this side's one table of state names, pinned to aquakin's `STATES`.
- **Every study kind has a view** (`results.SIMULATE` + `ANALYSIS_VIEWS` = `KINDS`).

## Sync rules (each was a bug found in the browser)

- **trame sends a value only when it differs from its last push** (`state.dirty`
  cannot force it; a page's first state does not count). A value that must reach
  the page again unchanged carries a new `revision` (`_resend_rows`,
  `_show_kept_selection`); a flag the page also sets, perhaps late, is sent again
  after `clear_state_client_cache`, in one message with the rows it describes (`mark_applied`, #2217). Push state set outside a page handler at once
  (`with self.state:`, `schedule_checks`), or a later change back is dropped.
- **Python owns the flowsheet.** The canvas emits only finished edits (`connect`,
  `move`, `remove`, `dropped`, `select`); dragging and wire drawing stay in it.
- **Apply Python's updates as a diff** (`syncNodes` / `syncEdges` in
  `ui-widget/src/FlowsheetCanvas.vue`): replacing Vue Flow's lists rebuilds every
  node (losing its measured size) and re-validates every edge, dropping some.
- **Wire validation sits on the handles** (`UnitNode.vue`), never on Vue Flow's
  canvas-wide validator (prop, `useVueFlow` options or store), which runs on every edge `addEdges` adds and refuses a used handle, dropping a wire Python holds.
  `tests/ui/test_widget_source.py` pins the placement. The page applies messages in the order sent only because
  `ordered.js` keeps wslink's reads in order (#2224): a value set twice in quick succession (`busy`) relies on it.
- **No echoes:** removals and selection changes the canvas makes while applying
  Python's update are not reported back. When Python keeps a selection the canvas
  did not make (unreadable form edits), `_show_kept_selection` sends it back.
- **A deleted unit and its wires are one removal** (one `remove`, one Undo),
  though Vue Flow reports two changes. Backspace removes only inside the canvas
  (`isDeleteKey`): Vue Flow listens on the document, so a dialog's reached it.
- **The form is edited in the browser and sent whole** on Apply (or when the
  aeration mode / model changes the rows); never a per-keystroke round trip (it
  lost clicks and overwrote text). Nothing above the fields changes height (a moved
  field takes the click): help is a panel below, `page._unit_status` fixed lines.
- **Unapplied form edits are never lost:** every form widget sets `sel_dirty`;
  while it is set the canvas's select event carries `sel_rows`, and `on_select`
  applies them to the unit selected until then (or keeps it selected, with the
  field-named error). Save, Open, Simulate and Run apply them first
  (`_apply_pending`) and wait when they cannot be applied. A reset of the form
  (`cancel_apply`, and a choice that cannot be applied) marks its first row
  with a new `revision` (`_resend_rows`); only there: a background redraw must
  never overwrite typing, nor clear `sel_dirty`, so `draw_form` redraws only
  rows that differ from those it last drew (not trame's last push, which a
  revision-marked resend makes differ from every redraw).
- **Apply and a choice that redraws the form block it (a row `waiting`, the
  form `inert`) until Python's rows, which replace any entry, arrive**: so
  `apply_form` / `reshape_form` send rows back on every path (`_resend_rows`).
  `fill` ignores `inert`: `tests/ui/test_browser_typing.py` refuses it while held.
- **Removing a wired port asks first** (`Flowsheet.dropped_by`, then `confirm_apply`).
  Icons are sent once; the Spec tab's text, the worker's `spec_text` (Save's writer: the page writes no YAML), only while it is open.
- **aquakin's checks run in the background** (`schedule_checks`, after
  `CHECK_DELAY` of quiet), each unit and the plant cached by its spec, so the
  canvas never waits; "None" is claimed only after a check finished. Read the
  document on the loop thread (`_unit_check`, `_plant_request`) and run only the
  worker call (`_ask_unit`, `_ask_plant`) in the executor. A page handler must
  not call the synchronous `_check_unit` / `_check_plant`.
- **Open, Save and New project go through aquakin** (`read_spec` / `write_spec` /
  `new_project`, `_off_page`), never a file written or copied here. A window's dialog (`window.pywebview.api`, `in_window`)
  passes its path to the handler, not `spec_path`; a browser tab types it.
- **Save refuses to overwrite work** (`_save_refusal`): each window is its own
  document, so it refuses a file whose sha256 changed since this window opened or
  saved it, and any other existing file, unless the user agreed to replace it in
  the window's Save dialog (`replace`). A change on disk (`reload_if_changed`,
  polled by `watch_disk`; a changed model file calls `forget_checks`, and a study's dialog refuses like Save) reloads unless unsaved; then it asks once, no "Save first".
- **The flowsheet's file** (`_spec_file`) is the one last opened or saved here;
  the toolbar path is only where Open reads and Save writes next. A new one has
  none: Save, Simulate and New study ask for one rather than writing into the
  server's working folder. `_project` follows the file, never a half-typed path.
- **Unsaved work is never dropped silently** (`_unsaved`, against the `_saved`
  snapshot; a move counts): Open asks (`_unless_unsaved`; "Save first" saves to the
  file, not the newly typed path); Run and Simulate save before a live study runs it, and refuse first a drawing aquakin cannot build (`studies._when_built`).
- **Studies:** a run is a `StudyRun` process, never a worker request (the worker
  kills a request after `TIMEOUT`; a run must not hold up checks or Save). Apply
  its events on the page's loop (`call_soon_threadsafe`); one killed before a
  checkpoint is reported cancelled. Another program's run shows from
  `list_studies`' `running` (`_list`); cancel it with the worker's `cancel_study`.
  **Replacing results and unfreezing ask first when there are results, deleting always**
  (`_ask`; `answer_study` takes each kind's action from a table), "Copy first" offered only
  with results (owner's decisions); Rename asks for the name in that dialog. Only replacing
  may be turned off ("Don't ask again", the Studies tab's switch), and both go through `Editor.set_ask_replace`: nothing watches the
  state, so code calls the method, never sets the state. The **CSV style** is the
  project's (`set_csv_style`, written by the worker into `aquakin.yaml`); the
  preference only seeds a project whose first study the editor creates.
- **Lists of records inside page state are nested, and the page does not redraw
  on a nested change**: every widget bound into one uses `repeated.bound` and
  every add / remove ends with `repeated.redraw` (the buttons do), or rows do not
  appear. Do not write a second set of row buttons. `sel_rows` is
  `client_only` (`page._build`): its redraws stay in the page, so a background
  redraw still compares with Python's last rows and leaves typing alone.
- **The study dialog's draft** is such state. The draft is sent whole on
  Create / Save and written by the worker (`create_study` / `update_study`);
  errors show beside the buttons. Switching kind keeps the fields both kinds
  have. A new study's `flowsheet:` is the open spec's path; an edited study keeps
  its own (`study_from` has no such field and would drop it). Each field heading
  carries the `<input id>-label` id Vuetify's `aria-labelledby` points at.
- **A measured channel may be a measure expression** (`.claude/rules/plant-analysis.md`):
  the channels widget is a `VCombobox`, so free text travels as a plain string
  the draft must not touch; aquakin reads it when the study is written.
- **Simulate** runs the spec's study (from `simulation_study`) through
  `run_study`, so replacing results asks like any study. **Studies are per folder
  but a spec is per file**: one study per spec (`simulation_name`); one whose
  `flowsheet` is another file is pointed back, and a frozen one is refused (it
  would run its snapshot, not the drawing).
- **A scheduled value is text, read by aquakin** (an influent's `Q`, `T` and
  `composition` entries, a flow setpoint, a `scheduled_port_map`'s pumps):
  `forms._scheduled` keeps a number a number (a constant is written exactly as
  before) and anything else as typed. Never parse an expression here; the
  background check or Save reports it. A mapping field is split into entries by
  `forms._entries` at commas outside brackets only (`clip(t, 0, 1)` is one value).
- **NaN is never a value** (`forms._finite`; `inf` / `-inf` mean "no limit"); a stored
  aeration species the model lacks becomes its oxygen, and its solids follow the model (`forms._oxygen`, `move_solids`, `settler_factors`, in
  `reshape_form` and `use_model`; `Flowsheet.wired_without_translator` only).
- **Labels and choice titles are the catalogue's** (`label`, `choice_labels`);
  a non-required `advanced` setting goes under "More settings".
- **The model panel's draft** (`model_draft`, `client_only`, pushed with a new
  `revision`) is sent whole when a field loses focus, checked in `_run_checks`
  (`run_model_checks`, cached) and answered in state of its own (`model_errors`
  ...), so a check never redraws typing. Apply checks the whole model, then
  `save_model_edits` writes it and the flowsheet; never write model YAML here,
  nor decide which units switch or what a rewrite loses (its dry run says). Matrix's **As written** edits the draft itself (a box redraws and sends it on blur); **Values** shows `model_document`'s `matrix` (as saved). A reaction or species is added or removed by Python (`model_form.add_reaction` / `remove_reaction` / `add_species` / `remove_species`), never a record built in the page, so the draft's one-entry-per-species shape has one source; a new species is filled in by the worker's `new_species`, never by a phase or unit guessed here. Edits that add or remove a species always open the save dialog, which shows the dry run's `references` (drop / block / warn) as they come: never decide here what a flowsheet or study loses.

## The widget build

`ui-widget/` holds the Vue source; `npm install && npm run build` writes
`aquakin_ui/widget/serve/` (`AK_DEV=1` keeps Vue Flow's development warnings;
read them when edges vanish). Vue is not bundled: trame-client provides it, hence
the `trame-client` floor in the `ui` extra. **Commit the rebuilt bundle with any
widget change**: the `widget` CI job fails when it is not a fresh `npm ci && npm
run build` (reproducible from `package-lock.json`). `scripts/check_ui_package.py`
fails unless the wheel carries the bundle and every `icons/*.svg`; a new file the
editor needs at run time goes in its `REQUIRED`.

**Never load anything from the network** (the editor runs offline): the typefaces
are inlined in the widget's stylesheet (`ui-widget/src/fonts.css`), which with
`ui-widget/src/page.css` styles the whole page. Its colours are `page.VUETIFY_CONFIG`'s, repeated
per theme as the `--ak-*` colours of `ui-widget/src/flowsheet.css`: change both.

## Testing

- An `Editor` test passes `worker=InProcessWorker()` (`tests/ui/inprocess.py`)
  unless the subprocess is its subject (those share `real_worker`); a run whose
  ending is not under test, `start_run=in_process_runs.start` (`hold()` keeps it
  running), never a patched `StudyRun`. Keep one real run per ending end to end.
- A test that needs the page's loop runs inside `asyncio.run`; a `state.change`
  handler fires only after `state.ready()`.
- An `Editor` test cannot see what trame drops (the first sync rule): pin that
  in `tests/browser`, which serves the editor and drives it in Chromium with
  Playwright (the `browser` extra and `python -m playwright install chromium`;
  skipped without Playwright; not in the fast gate). Run `pytest tests/browser`
  when a change touches the canvas or the form, after rebuilding the bundle, and
  add a page's files beyond BSM1 to the job's path filter.
- In `tests/browser`, the `page` fixture waits for the start-up checks
  (`checks_finished`), since every worker request queues behind a round. A test
  that starts a round waits for it (`checks_finished`, or `checks_done` for the
  Checks tab), never with a longer timeout; read Python's document from the
  header chip and messages through a recorder (the snackbar closes after four
  seconds); never a negative check with no sync point after it.
