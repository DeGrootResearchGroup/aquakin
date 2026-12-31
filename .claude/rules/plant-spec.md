---
paths:
  - "aquakin/plant/spec.py"
  - "aquakin/plant/catalog.py"
  - "aquakin/core/time_expr.py"
  - "aquakin/plant/influent.py"
  - "aquakin/__main__.py"
---

# Rules — flowsheet spec, unit catalogue, time expressions and influents

Split out of `.claude/rules/plant.md`.

**Expressions of time (`core/time_expr.py`).** An operating value that varies on
a schedule — an influent's flow, a setpoint — may be written as a function of the
plant clock (`"18446 + 4000*sin(2*pi*t)"`). `compile_time_expression(value,
time_scale=, what=)` reads one into a callable; a plain number compiles to a
constant, so a value that does not vary costs nothing. It compiles to plain JAX
arithmetic with **no Python control flow**, so it traces, differentiates and
batches inside the RHS; there is deliberately **no comparison or conditional**
(a value that switches uses `clip` or `step`), because an `if` on a traced value
cannot run. **Every leaf returns a float array** (`core/time_expr.py::constant`
for literals and named constants, `t` converted on read), never a Python float:
otherwise a sub-expression of constants, or a caller passing a Python `t`, runs as
Python arithmetic, where `1 / 0` raises instead of giving `inf`. The control-law
language (`plant/control_law.py`) shares this parser and the rule. `time_scale` is
the factor from the caller's clock to the clock the expression was written on. **The grammar is shared in spirit with
`core/parser.py` and follows Python's precedence**, including that a sign binds
*looser* than a power (`-2**2` is `-(2**2)`): `unary := ('+'|'-') unary | power`
and `power := primary ('**' unary)?`. Both parsers were changed together in
#699 — they had bound a sign tighter, which nobody predicts; keep them in step.
`sqrt` and `log` are **not** bound raw: they come from `core/kernels.py`, the
guarded definitions the rate language uses, because a clock starts every solve
at `t = 0` and that is exactly where their derivative is infinite. An unguarded
`sqrt(t)` leaves the forward solve correct and breaks only the gradient, which
surfaces as an exhausted step budget pointing at the integrator (#700 / the
shared-lexer PR); `log10` is written as `safe_log(x)/ln(10)` so there is one
guarded logarithm, not two. **A `step` whose argument is affine in `t` is a
switch a solve steps onto**: the parser records each `step` argument, and
`TimeExpression.switch_times` places it at the solve's own constant values (traced
or not); every plant source of an expression reports them (`InfluentExpression.switch_times`,
a `SwitchingSetpointUnit`) into `dynamic_solve.sampled_rhs`. One over `mod`/`floor` repeats, so it is a time and a period (`repeating_switches`, `RepeatingSetpointUnit`), found as the solve goes (`_solver.StepTimes`, #2087). One found by neither is counted (`ClockSwitches.unlocated`) and warned of once, by the plant (`plant/unlocated_switches.py`, `UnlocatedSwitchUnit`) or `parse_inlet`; a new source names its own. A new source of one does too, and names the constants that set it or a `floor`/`mod` jump (`switch_constants`, `core/jumps.py`), which every derivative refuses (#1912, #1967). New functions go in `FUNCTIONS`
(name → `(callable, arities)`), which the parser, the arity check and the
error messages all read, so they cannot drift. A function that is associative is
named in `core/precedence.ASSOCIATIVE_CALLS` rather than given a second arity: a
call carrying more arguments than it declares then folds left, so `max(a, b, c)`
is `max(max(a, b), c)` in **both** languages. The whole Python-agreement
contract — what matches and what deliberately does not — is pinned by
`tests/unit/test_python_consistency.py`; add to its corpus rather than writing a
one-off test when you touch the grammar.

**Influents: a record or a pattern.** `InfluentSeries` is sampled data
(`at(t)` interpolates); **`InfluentExpression`** is the same feed written as
expressions of time, for a load that follows a shape rather than a measurement.
Both satisfy the only seam the plant uses — `at(t)`, `.model`,
`in_time_unit(tu)` — so nothing in `plant.py` / `recycle.py` branches on which it
is. Differences to keep in mind: a declared unit is applied **as the expression
is evaluated** (folded into the compiled callable) rather than to stored arrays,
since a string cannot be scaled in place; and `in_time_unit` converts the `t` the
expressions are *given* and the flow they *return*, never the expression, so one
written in days still means days on an hourly plant. The catalogue's `Q`, `T` and
`composition` are `scheduled_number` / `scheduled_species_values`: `_influent`
builds the sampled constant series only from settings in the form `_feed_entry`
writes a constant record in (plain numbers, no `time_unit`, `units` or
`constants`, no species at zero) and an `InfluentExpression` from any others, so
every record `to_spec` wrote reads back bit-identically and a constant pattern
keeps its clock and units across a second save (#1423). The one test is
`influent.written_as_record`, which reader and writer share; a lab feed is judged
by its settings, not its characterized states. `spec._influent_entry` writes a pattern straight back as its own
settings (no `data/` table). **A spec influent's `t` and `Q` are on the plant's
clock unless its own `units["t"]`, then `time_unit`, says otherwise** (the
precedence `InfluentExpression` uses): `catalog._influent` reads
them so (`declare_clock`, never converting) and `_influent_entry` writes the
as-added feed (`plant._influents_added`, which keeps a table's file) for that
reading, with `time_unit` / `units` whenever the feed was written on another clock,
since the editor labels `Q` per the plant's clock and both must agree. A `time_unit`
the entry declared is written back even when it is the plant's clock: the reader
records it on the feed (`_aquakin_clock`, an `init=False` field like `_aquakin_lab`),
since after reading it is indistinguishable from none.

**An influent given as laboratory measurements (`lab:`, `fractions:`, owner's
decision on #1104)** is characterized by `characterize.characterize_lab`, the one
reading `characterize_influent` and the assistant's preview share, into the
`composition` the usual path builds; the feed carries a `LabRecord`
(`_aquakin_lab`, an `init=False` field like `_aquakin_source`), and
`spec._influent_entry` writes the measurements back from it, never the derived
states. Both settings are `written_when_set`, so a plain feed fingerprints as before.
`fractionate` works in g/m3 (`SALK` mol/m3); `characterize.in_model_units` puts its
states in the model's declared units for every caller (the CSV `column_map` too).

**Flow setpoints may be expressions too.** A setpoint annotated `float | str`
is the catalogue's `scheduled_number`, and `SetpointSplitter.output_port_flows`
is `scheduled_port_map` (a `port_map` whose values may be expressions; its keys
are output ports like a `port_map`'s). `_arguments` passes a number as a float
and an expression as its text, which the unit compiles
(`flow_setpoint.build_setpoints`), and `_canonical_settings` writes a number
through `_canonical_number`, so a constant setpoint fingerprints exactly as it
did when it was a `number`. Its `flow_signals` (pumps on a control signal) is
`port_signals`: its keys are output ports, its values signal names, written as text. Unlike an influent's, a setpoint expression has no
clock of its own: it is on the plant's clock, like every unit setting.

**Unit catalogue (`plant/catalog.py`, the `aquakin` command).** Front ends
(the flowsheet editor prototype) learn the unit types from
`aquakin.plant.catalog`, never by importing unit classes. A kind's *settings* are
read from the class: constructor signature (types mapped to front-end types
such as `number`, `port_name`, `aeration`, `records`, `tagged`, `unsupported`), dataclass default
factories, and the docstring's `Parameters` section for help. A setting listed
under the docstring's `Other Parameters` (or naming a port) is `advanced`, which
a form folds away; to hide a setting, move its entry there, never list it in
code. A setting's `label` is `label_of(name)` (abbreviations in `_LABEL_WORDS`),
sent with `to_json`; front ends never make their own. Only what the
signature cannot say is declared per kind in `_build_kinds`: label, category,
port rules beyond the naming convention (`input_port`/`input_port_names` are
inputs, every other `*_port` and the port-keyed mappings are outputs, in
constructor order; fixed ports such as the splitters' `in`, the mixer's `out`,
the storage tank's `out`/`bypass` are `PortRule(form="fixed")`), GUI-friendly
defaults for required port settings, and `exactly_one_of` groups. `catalog()`
also sends `stream_roles` (`performance.ROLES`), the stream names a front end
suggests, so a role is defined once.
**A setting whose value is a class's constructor arguments** reads and writes them through one set of functions: `record_settings` / `record_plain` (fill every argument from its default, check each by name and type, refuse an unknown one) and `kind_settings` / `kind_plain` for a mapping that picks the class by `kind`. A connection's translator, an SBR's `phases` (`records`, the classes in `_RECORDS`) and its `settling` (`tagged`, in `_TAGGED`) all use them, and the catalogue sends each such setting's `fields` (per kind for `tagged`); a new one is a row in those tables, not another reader. `filled_value` is the canonical form (every argument written), and `filled_aeration` an aeration's, so leaving a default out does not change `spec_fingerprint`. **A unit setting added after plants were first saved is marked `metadata={"written_when_set": True}`** on its field (`size_parameters`, `constants`, the IFAS diffusivities; the aeration's `kla_signal`, `stripped`, `air`): `unit_settings` leaves it out at its default even with `full=True`, and `spec_fingerprint` drops it at its default (inside an aeration, both through `catalog.aeration_field_unset`), so an existing plant's studies do not turn stale on upgrade (`tests/golden/fingerprints/projects.json` pins the example projects' flowsheet fingerprints). **A setting or port that applies in one mode only** carries `when` (`{setting, values}`, or `{setting}` alone for "while it is set", as the
expression controller's `measured` port with a `model`; declared per kind through `_kind(overrides=)`; `catalog.applies` and `aquakin_ui.catalog.applies` read it, pinned by the catalogue and form tests): the SBR's holding-volume settings and `overflow_port` with `feed: storage`, and its `waste_port` while `waste_flow` is set (a port that depends on a record's field keys on the setting the unit requires with it, so `applies` needs no record form). A `Literal[...]` annotation is a `choice` setting with `choices`; an `ArrayLike` one is a `number`, an array staying Python-only (refused at write by `_setting_value`, never written as a list); a mode the class defaults to `None` only to refuse it with its own message (the SBR's `feed`) is marked required in those overrides, so the catalogue, the spec reader and the form treat it as required. `check_unit` builds the real unit and is the authority. **When adding a unit
class or changing a unit's ports**, add or update its kind:
`tests/unit/test_plant_catalog.py` builds every kind and compares the
rule-derived ports with the built unit's, and fails if an exported unit class
has no kind. `aquakin serve` (`aquakin/__main__.py`) is a JSON-lines worker
(`catalog`, `models`, `model`, `check_unit`, `check_spec`, `fingerprint`,
`read_spec`, `write_spec`, `spec_text` (the editor's Spec tab, `dump_yaml`), `ping`, `check_model` (`plant/model_check.py`, the
assistant's tool too), and the model panel's `model_document`,
`check_expression`, `new_species`, `check_model_edits`, `save_model_edits` from
`plant/model_edit.py`, which validates an edit by loading and compiling the
exact text it would write, and saves through `_plan_model` / `_check_writes` /
`write_spec` so the model file and the flowsheet are written together; a save that adds or removes species reports
where the flowsheet names one through `plant/species_references.py`, the one reader of those references, and the
worker adds the studies' through `study_references`, since `plant` may not import `study`).
Replies go to a private duplicate of the process's stdout and descriptor 1 is
pointed at stderr while serving (plus a Python-level redirect per handler), so
no other output can corrupt a reply; a failed request, or a reply that is not
strict JSON (NaN), gets `{"ok": false, "error": ...}` without stopping the worker.
**An error is `{"error": message, "type": class name}`**
(`plant.errors.error_reply`): a refused request, `check_unit` / `check_spec`
results and the study run's error event all use it. Never format
`f"{type(exc).__name__}: {exc}"` into a message a front end shows. The commands
`aquakin_ui` sends, and the study states and kinds it names, are pinned by
`tests/ui/test_protocol.py` (see `.claude/rules/ui.md`).

**Unit groups (`units.UnitGroup`, `plant/unit_group.py`).** A unit a user places as one but the
plant builds as several (`ActivatedSludgeTank`: one `CSTRUnit` per zone, a `SetpointSplitter` for
its internal recycle): its `layout()` gives the member units (`"<group>_<part>"`), their internal
wiring and the member endpoint each of its ports is. `Plant.add_unit` checks every name, then adds the
members and keeps a copy of the group in `plant._unit_groups`; `_parse_endpoint` resolves
`"<group>.<port>"` through `member_endpoint`. The members are ordinary units, so nothing downstream
(control loops, energy, balance, results, parameters `"<tank>_<zone>.kla"`) knows about groups: keep it
that way. `check_unit` accepts a `UnitGroup`. `to_spec` writes one entry where the first member was added,
**read back from the members** (`ReadBackUnitGroup.read_back`: they are what the plant solves, #2040),
never the object the user gave; a member setting the group cannot say is a `SpecError` naming it. It skips
the internal connections (`is_internal`) and refuses a member endpoint that is no group port (`spec_endpoint`).

**Flowsheet spec (`plant/spec.py`, `Plant.to_spec` / `Plant.from_spec`).** A
plant as a file (format 2), built on the catalogue. Units are keyed by their
stable name (the plant's unit name; `Plant.labels` holds optional display text)
and written with **every** setting (`catalog.unit_settings(full=True)`; unit
attributes must mirror the constructor arguments for this to work) plus the
aquakin version, so a later change of default cannot change a saved plant.
Connections are `"unit.port -> unit.port"` or `{from, to, translator: {kind, ...}, seed: {Q, T,
concentrations}}`; a seed is written in the **destination** unit's model (it stands for the stream
arriving after any translator). **A removed translator setting still arrives in saved files**:
`former_settings.py` drops one the models now give and refuses any other, for every reader and
`write_spec`. A `kind: influent` unit is an `InfluentSeries` wired with `add_influent`: constant
(`Q`/`T`/`composition`) or a `series` table file (`read_influent_table`, which records the file on
the series; `write_influent_table` round-trips bit for bit) recorded under the spec's `files:` with
its sha256. `to_spec(path)` refers to a table inside the spec's directory and otherwise writes
`data/<name>.csv`; without a path a time-varying influent is refused. **A unit setting held as a table file**
(a `Sensor`'s `noise`, a `RecordedSignal`'s `record`) is the catalogue type `table`, a row in `catalog._TABLES`
(its reader and writer; a `(t, value)` record subclasses `time_record.TimeRecord`), never another reader: `write_spec` plans it with the
series through `_plan_table` (`data/<unit>_<setting>.csv`), `to_spec` names its
file through `_TableRefs`, and `spec_inputs` keys it `table:<unit>.<setting>`. **`write_spec`** (behind `to_spec(path)`
and the editor's Save) plans everything before touching the disk: each unit's
settings are checked with `validate_settings` (unset required settings are allowed,
so a draft saves) and canonicalized (`_canonical_settings`: every number a float,
infinities `"inf"`), the output is checked as strict JSON (no NaN), and the planned
copies are checked for conflicts (`_check_writes`); only then are files copied and
the spec replaced atomically (`result_files.write_text_atomic`, UTF-8: every file
a spec, study or result reads or writes passes `encoding="utf-8"`, never the
locale's). Before writing it checks the whole document as the reader does
(`_check_document`: the Pydantic schema, each connection's form and translator),
so a save never writes a spec `from_spec` refuses. Its YAML is written by `utils/yaml_text.dump_yaml`
(no anchors or aliases), the writer of every YAML file a person reads; an
unset endpoint is left out, but a unit's unset settings are written as `null`. A model file whose `extends:` chain leaves the
project folder has its **whole chain** copied into `models/` (`_plan_model`: the
model as `<name>.yaml`, each base beside it with its `extends:` line rewritten
textually so comments survive; a project model is rewritten in place). An
in-memory influent table is rendered to bytes first, so saving twice is
idempotent. `spec_fingerprint(spec)` hashes what is simulated (canonical settings
with catalogue defaults filled in, wiring, streams, endpoints, model and table
content fingerprints) and leaves out layout, labels, name, file locations and
the aquakin version; results should record it to detect staleness. The defaults
are `UnitKind.defaults()`, where a Python-only `unsupported` setting is unset
whatever its constructor default: no plain settings may hold it, and strict
validation would refuse the value. NaN is no
setting anywhere: `catalog._is_number` and the Pydantic schema
(`allow_inf_nan=False`) refuse it and `_plain(nan)` raises. A file model may not
take a shipped model's name (refused on read and write), and
`composition_base` gives a same-named model the shipped table only when the
species match. Parse errors from `load_spec_file` are `SpecError`s. Every
model is listed under `models:` as `shipped` or a YAML file path relative to the
spec, with a sha256 of its content (`extends` resolved; a mismatch on read is a
`SpecWarning`), and the plant's defaults for its parameters (`parameters:`,
`Plant._parameter_defaults`, set by `build_bsm1` and `build_bsm2` through
`bsm2.set_benchmark_defaults`) when it has any: written only
when set and a `parameters:<model>` fingerprint input only when set, so older
specs keep their fingerprints; a snapshot or a model rename carries them. An
entry's `parameter_set:` is applied by the loader, so the model's own fingerprint
covers it: digest a `models:` entry only through `_ref_fingerprint`, and pass the
set wherever a model is loaded by its entry. A snapshot writes the set's values
into its model file and names none. A model is recognized by the provenance `load_model` /
`load_model_from_file` record on it (`_aquakin_source`, a `core.provenance.Source`
in an `init=False` field the loader sets after construction, so a
`dataclasses.replace` copy such as `bsm2_asm1_model()` does not carry it and is
refused rather than written under the shipped name); this survives
`clear_model_cache`. Reading validates the document with Pydantic and each
unit's settings strictly with `catalog.validate_settings` (unknown keys with a
did-you-mean, exact types), and reads YAML with YAML 1.2 scalars
(`load_yaml`, `utils/yaml_text.py`). Controllers derived from a closed-loop `Aeration` / feedback
`DosingUnit` are recorded in `plant._derived_units` by `_materialize_control_loops`
and left out (with their measurement taps), since they are
derived again. Every refusal is a `SpecError` naming the unit / connection / option. **The
reader fills in no setting a constructor requires**: a required setting the
catalogue gives a placement default (`_kind(defaults=)`, other than a port
name) is in `UnitKind.spec_required`, and `plant_from_spec` refuses it unset
(`unset_spec_required`), and `write_spec` leaves it out rather than write that default as the user's; a stream or endpoint must name a unit and port the
plant has (`_check_endpoint`), and a draft-only key (`_DRAFT_KEYS`) is dropped
by the reader, the writer and the fingerprint alike.
`check_spec(spec, base_dir=)` builds the plant and returns `Plant.check` (the
`aquakin serve` `check_spec` command). `Plant.add_unit` / `add_influent` refuse
names with `.`, `->` or whitespace and a unit named after one of the plant's
models (`_check_unit_name`; such a name made `parameter_index("asm1.muH")` return
a flow setpoint), and `_plant_param_index` raises on any duplicate key. Pinned by
`tests/integration/test_plant_spec.py`: BSM1 (ideal and Takács) and a two-model
plant (translators, temperature seed, reagent, influent T) rebuild with an
identical spec, initial state and bit-identical RHS, and the
`aquakin/projects/bsm2` project (its 15 °C ASM1 a model file extending `asm1`)
rebuilds `build_bsm2`'s plant bit-identically, its default parameters included.

**The temperature model is `options: temperature_model`** (`spec.TEMPERATURE_MODELS`:
`algebraic` | `heat_balance`, the classes of `plant/temperature.py` by exact type; a
subclass is refused by `to_spec`). `plant_from_spec` sets it after the units and wiring and
before `share_as`. `to_spec` / `write_spec` always write it (every setting written), but
`_fingerprinted_options` drops the default `algebraic` from `spec_inputs`, so a spec written
before the option existed keeps its fingerprint (and its studies stay fresh). A new option
with a default must do the same.

