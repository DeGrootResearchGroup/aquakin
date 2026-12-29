---
paths:
  - "aquakin/study/**"
  - "tests/integration/test_study.py"
  - "tests/integration/test_study_evaluate.py"
  - "tests/unit/test_study_files.py"
  - "tests/integration/test_study_form.py"
  - "tests/ui/test_study_form.py"
  - "aquakin/utils/result_files.py"
  - "aquakin/plant/saved/**"
  - "tests/integration/test_saved_results.py"
---

# Rules — `aquakin/study/` (studies)

A study is one analysis of a flowsheet project, saved in the project with its
results; a `calibrate`, `profile` or `fisher` study may instead study a batch
reactor (`reactor:`, below), a `design` study always does, and a `posterior`
or `evaluate` study reads another study's results (`fit:` / `simulation:`, below). The design and the owner's decisions are in
`.claude/notes/studies-design.md`; this file is how the code realizes them.

## Modules

`common.py` (file names, kinds, states, `StudyError`, time grids) < `influents.py` (`StudyPlant`) < `templates.py` (`new_project`) < `running.py` (the run in
progress) < `project.py` (the project's `aquakin.yaml`) < `analysis.py` (what both targets share) < `reactor.py` (the reactor target) <
`restore.py` (a saved plant) < `evaluation.py` (the evaluate kind) < `simulate.py` (a flowsheet
study's plant, a simulation's run) < `study.py` (schema,
run, check, freeze) < `rebuild.py` (`rebuild_run`), `manage.py` (delete, rename) < `form.py`, `query.py` (`read_results`), `preview.py`,
`balance.py` (`study_mass_balance`), `size.py` (`estimate_results`) < `charts.py`
(`study_charts`), `species_references.py` (`study_references`). A lower module never imports a higher one; `study.py` re-exports what tests and the worker take. The results
folder (index, statistics, unit states, writer, reader) is `aquakin/plant/saved/`.

## Files of a study (`<project>/studies/<name>/`)

| file | written by | holds |
|---|---|---|
| `study.yaml` | the user / the editor, **never rewritten by the runner** | `study:` inputs, validated strictly (`_Study`, Pydantic, `allow_inf_nan=False`) |
| `run.yaml` | `run_study` | the run record: times, aquakin version, `spec_fingerprint`, `spec_inputs`, the study's own fingerprint (`_study_fingerprint`: settings + any file they read), outcome / error, `results: {path: sha256}`, and `warnings` (owner's decision on #1900): `class` + `message`, at most `KEPT_PER_CLASS` a class then one entry with `left_out`, each with `scenarios` in a scenarios study; `[]` is none, no entry is "not recorded", never "none"; in no fingerprint; collected for every kind by `_run_held` (`utils/run_warnings.py`), never by a runner |
| `results/` | `run_study` | result files (`aquakin/utils/result_files.py`), every value keyed by name, `index.yaml` and `statistics.yaml` (`plant/saved/`) |
| `results.partial/` | `run_study` | where a run writes; renamed to `results/` only on success (a killed run leaves it; the next run deletes it, copies leave it out) |
| `running.yaml` | `run_study` (`RunLock`) | present while a run is in progress, **held under an OS lock** (`flock` / `msvcrt.locking`): when it started, its pid, its latest progress; removed at the end; one nobody holds (a killed run) is ignored |
| `cancel` | `cancel_study` | asks the run in progress to stop at its next checkpoint; cleared when a run starts and ends |
| `last_attempt.yaml` | `run_study` | the record of a run that failed or was cancelled while earlier results stood (they are kept; `check_study` notes it; a success removes it) |
| `frozen.yaml` | `freeze_study` | its presence means frozen; the snapshot's fingerprint and `spec_inputs` at freeze time (never recomputed: a spec from an older aquakin may not read through the current catalogue) |
| `snapshot/` | `freeze_study` | `flowsheet.yaml`, `models/` (every model **flattened**: its `extends` chain merged in, shipped models included as `copy_of: shipped`), `data/`; a reactor study's: `models/<model's file stem>.yaml` (flattened) and `data/` (its experiments' tables) |

## Rules

- **Results are keyed by name.** Parameters as `"<model>.<param>"`, plant
  states as `{unit: {state name: value}}` (`Plant.named_state`, unit
  `state_names()`), trajectories as CSV columns `<stream>.<species|Q|T|channel>`,
  matrices with named rows and columns. Floats are written with `repr`, so files
  read back bit for bit. Never store a vector by position.
- **Staleness** (`check_study`): `not run` / `failed` (`run.yaml` outcome) /
  `damaged` (a result file missing or with another sha256) / `stale` (study
  inputs changed; live: `spec_inputs` differ, with the changed key named;
  frozen: the run's fingerprint differs from the snapshot's) / `fresh`. A
  different aquakin version is a **note**, never stale (owner's decision).
- **A run replaces results only when it succeeds** (owner's decision after a
  cancelled run left a study unrunnable): it writes into `results.partial/`,
  and only a finished run removes the old `results/` and renames. Without
  earlier results a failed or cancelled run writes `run.yaml` as before
  (state `failed` / `cancelled`); with them it writes `last_attempt.yaml` and
  the study keeps its state. "Has results" means a finished `run.yaml`, so a
  failed or cancelled study runs again without `replace`.
- **Calibration and profile fit the likelihood** (`loss="nll"`, owner's
  decision; least squares stays a Python option): `_check_kind` requires `sigma`
  or `estimate_sigma`, a `sigma` list one entry per measured channel
  (`_fit_sigma` passes an array, broadcast over the times; a list would mean one
  per dataset).
- **Replacing results needs `replace=True`** (the message points at `copy_study`);
  **unfreezing deletes them and needs `discard_results=True`** (they do not describe
  the live plant), and so does **deleting one with results**; a delete only moves the
  folder to the project's `trash/` (owner's decisions). The editor asks first and offers
  a copy. Delete and rename refuse a study another names in its `_SOURCES` field,
  read as raw YAML so an invalid study counts: nothing may name a missing study.
- A flattened model has no `extends`, so `composition_base` finds its shipped
  base by an unambiguous species match (`_base_by_species`) and borrows its table
  (an older copy declares none); keep that working when changing
  `aquakin/utils/composition.py`, or measured channels break in frozen studies.
- **A kind is one entry in each registry**, all keyed by `KINDS` (which
  `_Study.kind` accepts): its runner in `_RUNNERS` (`(folder, study, out,
  progress) -> files`; a flowsheet kind's is its `_PLANT_RUNNERS` analysis
  wrapped by `_on_plant`, which builds the plant), its required fields in `_REQUIRED`
  (`simulate`'s are `()`; `_check_kind` refuses one that saves nothing), its
  form entry in `form._KINDS`, its result reader in `form._READERS`, its charts in
  `charts.CHARTED` (drawn here, shown by the editor as SVG; `_none` for a kind of tables; a chart
  spec holds every saved row, since its maximum and counts are stated from it: only a renderer thins),
  and its view in `aquakin_ui/results.py` (`ANALYSIS_VIEWS`, or the editor's own for
  `SIMULATE`), and its fields in `common.KIND_FIELDS` / `REACTOR_KIND_FIELDS`: `_check_kind` refuses another kind's setting not at its default (#1485). `tests/unit/test_study_kinds.py` and `tests/ui/test_protocol.py` pin that each registry holds exactly `KINDS`. Never
  dispatch on a kind with an if / elif whose last branch assumes one: an unknown
  kind raises (`form._reader`, `results.analysis_view`).
- **Result file names are the module constants** in `common.py` (`FISHER_FILE`, ...;
  `STUDIES_DIR`, `STUDY_FILE`, `SPEC_FILE`; a saved fit's `PARAMETERS_FILE`, `FIT_FILE`,
  `COVARIANCE_FILE` from `aquakin/integrate/calibration/saved.py`), used by the writer and
  the reader alike, never a bare literal. They are the stored format and do not change
  (a test pins their spelling). Kinds and their files:
  - `simulate`: no `time` → steady state (`streams.yaml`, `measured.yaml`);
    with `time` → `streams.csv` / `measured.csv` and `states/<unit>.csv` (owner's
    decision: every unit's state by default, `states`); `boundaries` (default on)
    adds the outlets (`plant_outlets`, also the editor's Simulate) and, in time,
    the influents to the streams; always `final_state.yaml` and `parameters.yaml`.
  - `fisher`: `fisher.csv`, `summary.yaml` (values, transforms, std or null
    when singular, the four design criteria), `parameters.yaml`.
  - `calibrate`: observations from `data:` (a `write_trajectory` table, a `<stream>.<channel>`
    column per channel, so channels must be named; every data reader passes its target units to `read_trajectory(units=)`, which converts a `name [unit]` header, and scales `sigma` by the column's `trajectory_factors`); the saved fit by `save_calibration`, channel
    names as `outputs`, so `load_calibration` reads it (an older run's `fit.yaml` without
    `format` stays readable by the study readers); `fitted.csv` (the fitted channels at the data times).
    Priors are off unless `use_priors: true`; a file without the key keeps them on only if its `run.yaml` is from before runs recorded `use_priors`.
  - `profile`: the calibrate fields plus `profile` and `grid`; `profile.csv`
    (`write_table`) and `profile.yaml` (MLE, interval).
  - `rank`: `candidates` (named sensor sets) and optional `base`; `ranking.csv`.
  - `posterior`: `fit` (a calibrate study's name) and the sampler's settings;
    `draws.csv` (one column per fitted parameter, the chains stacked),
    `posterior.yaml` (per parameter optimum, mean, std, quantiles, R-hat, ESS).
  - `evaluate`: `simulation` (a simulate study's name), `window`, `limits`, `costs`, and
    the other `EvaluationSettings` fields by name (its default when unset); `evaluation.yaml`
    (`PlantEvaluation.as_dict` but its limits, with each figure's unit and `cost.prices`, which older results lack) and
    `compliance.csv` (one row per limit).
  - `design` (reactor only): `design.yaml`, the optimized experiments as an `experiments:` list
    (owner's decision on #933: it pastes into a fisher or calibrate study), the criterion and
    each parameter's std at the start and at the optimum.
  - `scenarios` (`.claude/notes/scenarios-design.md`): each `scenarios/<name>/` is written by
    `_run_simulate` with its own index (`build_index` leaves it out); read one by `scenario=`, never
    a path. `comparison.csv` takes every number from `evaluation_figures`, and a sweep's charts
    (`sweep_chart`) take theirs from `comparison.csv`: never a second way.
  Data, initial-state and influent files (a scenario's included) are part of the study's fingerprint.

## Saved results: index, statistics, reading a slice (`plant/saved/`, `query.py`)

- **Every run writes `results/index.yaml`** and, with series in time,
  `statistics.yaml` (`write_summaries`, hashed like the other files); an index
  missing is built on read (`read_index`), both by `build_index(out,
  _index_inputs(folder, study))`; new series groups extend `_index_inputs`.
  The run and `read_results(stats=True)` compute statistics through one
  `table_statistics` (°C by `in_celsius`), so the file is what a reader gets.
  A `states/<unit>` table's `units` and `phases` come from the unit's layout (`state_units`), never its stream's model.
- **One writer and one reader for every folder of saved results**: a study's run
  in time and `PlantSolution.save` write through `write_solution`; `read_results`
  and `SavedResults.read` read through `read_slice` (owner's decision: a script's
  results are a study's). A study adds only its own (data table, rebuilt stream)
  and turns `ResultsError` into `StudyError`.
- **`study_results` returns nothing with a time or draw axis** (owner's
  decision): series, a fit's `fitted` and `data` (via `_index_inputs(...).observations`,
  a deleted experiment table left out) and posterior draws come from
  `read_results`, for every front end. `T` is shown in °C; files keep kelvin.
- **An unsaved stream (`"stream:<name>"`), a run's mass balance and an evaluation's
  plant are rebuilt by `restore.py`** from `states/*.csv` (owner's decision D4): a fresh
  simulation that saved every unit's state, else refused, saying `states: all`. Above
  `study.py` go through `rebuild_run`, which checks the study; the evaluation checks its source,
  and without every state reads the saved streams instead (`saved_stream_series`, #1133).
- **A run writes CSV in its project's style** (`aquakin.yaml` `results.csv`,
  owner's decision) through `csv_style(...)` around the runner, never a style
  passed by a runner; **every reader detects a file's style** (`detect_csv_style`),
  so a changed setting leaves results readable and nothing stale (no fingerprint).

## The reactor target (`reactor.py`, owner's decisions on #691)

- **`reactor:` (`model`, `conditions`, `integrator`), `experiments` (`data`,
  `initial`) and `observed` replace the flowsheet.** `flowsheet:` and `reactor:`
  are exclusive (`_check_target`; `flowsheet` counts as given when it is in
  `model_fields_set`); with neither the study is the default flowsheet's, and
  `experiments` / `observed` without a reactor are refused. Batch reactors only.
- **Kinds**: `reactor.REQUIRED` lists the kinds that take a reactor and their
  required fields; any other kind is refused by message ("the simulate kind
  does not take a reactor target yet"). A flowsheet-only setting given to a
  reactor study is refused (`_FLOWSHEET_ONLY`), never silently ignored.
- **Planned experiments** (`fisher`, `design`: `reactor._PLANNED`) read no
  data; each takes its own `t_obs` or the study's (`_check_planned`), built by
  the one `reactor._planned`, which passes `time_unit` to `Experiment` so times
  and `time_bounds` stay in the study's unit. A fit's experiments take their
  times from their data and refuse a `t_obs`. Experiments already run are
  `base_experiments` (owner's decision; `base` is the plant rank's sensor set).
  A design has no flowsheet form (`study_form` gives it no `fields`, so the
  editor's dialog does not offer it), and `_RUNNERS["design"]` is
  `run_reactor_study`.
- **Every other setting is shared by name** with the plant kinds (`free`,
  `parameters`, `sigma`, `estimate_sigma`, `transforms`, `laplace`, `profile`,
  `grid`, `t_obs`, `time_unit`, ...). Share the analysis code: the fit options,
  the data reading and the Fisher / profile writers are `analysis.py`'s, called
  by both targets' runners; never copy a plant runner for the reactor.
- **Dispatch on the target in one place**: `_run_held` calls
  `run_reactor_study` for a reactor study and `_RUNNERS[kind]` otherwise, and `_inputs` gives either
  target's `spec_inputs` / `spec_fingerprint` (the reactor's: `model:<reactor.model>`
  and `data:<file name>`), so `run.yaml`, staleness, `results.partial/` and
  `frozen.yaml` are the same code for both.
- An experiment is named by its data table's stem (unique, checked), and its
  results are keyed `<experiment>.<species>` (`fitted.csv` on the union of the
  experiments' times, `nan` where one has no sample). `calibrate` writes its fit
  with `CalibrationResult.save`, so `aquakin.load_calibration` reads it.
- A model reference is a file when `plant.spec._is_file_base` says so (the
  `extends:` rule), relative to the study folder; `create_study` /
  `update_study` store a project-relative or absolute one relative to it and
  copy each experiment's table in. A frozen study reads the snapshot's model and
  tables (`frozen=` on the `reactor.py` functions).

## Kinds that read another study (posterior, #932; evaluate, #1036)

- **One `_Source` record per such kind in `_SOURCES`** (the field naming the
  study, its kind, its inputs' key prefix, its snapshot folder, the messages'
  words), served by `_source_of`, `_source_inputs`, `_fresh_source` and
  `_freeze_source`; never a second copy. Such a study has no target of its own
  (`flowsheet: false` / `None`), refuses a source not fresh or running, takes
  the source's inputs, settings and results hash (under `fit/`, `simulation/`)
  so it goes stale with it, and freezes a copy of it, results included.
- **A posterior re-enters the fit at the saved optimum** (one start, Laplace on)
  through the calibrate study's own fit code (`_fit_plant`, `reactor._fit`):
  the sampler needs the fit record a saved calibration lacks. Never rebuild the
  objective a second way. **An evaluation and its charts read the simulation through
  `evaluation.saved_simulation`**, which decides once between the rebuilt plant
  (`evaluate_plant`) and the saved streams (`evaluate_streams`); never a second
  evaluation of a plant, nor a chart that decides for itself.

## Running

- **A flowsheet study's plant is built only by `StudyPlant.build`** (`simulate.study_plant`, or
  `scenario_plant` with a scenario's own `influents:` over the study's), so a run, a rebuilt run and an evaluation
  see one plant. Never keep a `Plant` between runs: rebuilt plants of one spec share compiled solves
  (`plant-solve.md`), while a kept plant carries one run's changes into the next; a runner
  that changes the plant (a temperature, a unit) gets its own compile, by design.
- **Progress and cancel** (`aquakin/progress.py`): `run_study(progress=)` passes the callable
  to the analysis; `Cancelled` (a `BaseException`) stops it, recorded as state `"cancelled"`.
- **One run of a study at a time, from any program** (`running.py`):
  `run_study` takes `RunLock` before anything else it writes, and every
  report goes through `RunLock.report` (records progress, raises `Cancelled`
  when `cancel` exists) before the caller's callback. A run in progress is a
  **field** (`StudyStatus.running`, `list_studies`' `running`), not a state:
  `state` stays that of the results it had. Anything that changes what a run
  reads or where it writes (freeze, unfreeze, update, delete, rename) calls
  `refuse_while_running`; `copy_study` leaves both files out. Never decide
  "running" from a process handle or a pid alone: `run_state` asks the lock.
  Rewrite `running.yaml` in place (the lock is on that file; replacing it
  would release it), and remove it before releasing the lock.
- **Setting a study up** (`form.py`): `study_form()` describes every `_Study` field and each kind's fields and
  required ones; a test pins that it covers every field but `kind` and `flowsheet`, so a new setting needs an entry.
  The editor's dialog shows only `fields`, so it refuses to edit a reactor study (saving would drop the reactor).
  `create_study` / `update_study` validate exactly as a run reads (`_Study` + `_check_kind`) and copy a data or
  initial-state file in, never overwriting another of that name. `by_group` splits `<stream>.<channel>` columns by the
  study's own stream names (a stream name may hold a dot). The worker answers every study function.
- **A model edit never rewrites a study** (owner's decision on #929): `study_references` reports each live study of the flowsheet (or of the model file, for a reactor study) whose settings or files name a removed species, and each one blocks the save until the user edits it; a frozen study reads its snapshot and is left out.
- **Records are replaced atomically** (`write_yaml`); an unreadable `run.yaml` is `damaged` (`_read_yaml`); an influent table is on the plant's clock (`influents._FEED`).
- **States**: `STATES` lists every state `check_study` reports (`RESULT_STATES`
  those with results); the worker adds `UNREADABLE` (`list_studies`) for a listed
  study whose `study.yaml` cannot be read. A new state goes in `STATES` and in `aquakin_ui`'s
  `STATE_COLOURS` (`tests/ui/test_protocol.py` pins the match). Front ends read
  `has_results` rather than deciding from a state's name.
- **A `flowsheet:` given as an absolute path** (the editor's open spec) is stored relative to the study folder, and left out when it is the default.
- The editor uses studies through the worker's commands (`aquakin/__main__.py`)
  and runs one as its own process, `aquakin study run --json <path>`
  (`aquakin_ui/jobs.py`'s `StudyRun`), never a worker request (`ui.md`).
