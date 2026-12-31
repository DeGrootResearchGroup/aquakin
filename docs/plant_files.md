# Flowsheet files, studies and the editor

A plant can be saved as a flowsheet file, analyzed in *studies* that keep their
results beside it, and drawn and edited in a browser. The examples save the
BSM1 plant from [Plant-wide simulation](plants.md):

```python
import aquakin
from aquakin.plant.bsm import build_bsm1

model = aquakin.load_model("asm1")
bsm1 = build_bsm1(model)
bsm1_feed = {"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
             "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
bsm1.add_influent("feed", model.influent(bsm1_feed, Q=18446.0))
```

## Saving a plant as a file

A plant can be written as a YAML (or JSON) file and rebuilt from it:

```python
bsm1.to_spec("flowsheet.yaml")
rebuilt = aquakin.Plant.from_spec("flowsheet.yaml")
```

The file lists every unit by its name, with an optional display `label` and all
of its settings (defaults included, so the file means the same plant whatever
the defaults of a later aquakin), the connections as `unit.port -> unit.port`,
the influents, named streams and recycle options, and the version of aquakin
that wrote it:

```yaml
format: 2
aquakin: 0.3.0
name: BSM1
models:
  asm1: {source: shipped, sha256: ...}
units:
  feed: {kind: influent, model: asm1, Q: 18446.0, composition: {SI: 30.0, SS: 69.5, ...}}
  tank3: {kind: cstr, label: Aerobic zone 1, model: asm1, volume: 1333.0, ...}
connections:
  - tank2.out -> tank3.inlet
```

Every model a unit uses is listed under `models:`, either a shipped model or a
model YAML file beside the flowsheet. A model file can `extends:` a shipped
model, so a variant is a few lines: BSM2's ASM1, with its parameters referenced
to 15 °C, is a `models/asm1_bsm2.yaml` that names `extends: asm1` and lists the
parameters it changes ([Inheriting a model](model_format.md#inheriting-a-model-extends)).
Each model carries a fingerprint of its content, and reading a flowsheet whose
model has changed since it was written warns. A model's entry may also list
`parameters:`, the plant's defaults for some of the model's parameters in place
of the model's own: `build_bsm1(load_model("asm1"))` writes the benchmark's set
as `asm1: {source: shipped, sha256: ..., parameters: {muH: 4.0, KS: 10.0,
...}}`. A name the model does not have is refused.
`parameter_set: koch_2000` loads the model with a published set, below `parameters:`.

A time-varying influent is kept as a table file beside the flowsheet (columns
`t`, `Q`, optionally `T`, and species; see `aquakin.plant.read_influent_table`).
`to_spec(path)` writes it to `data/<influent>.csv` unless it was already read
from a table inside the flowsheet's folder.

An influent's times and flows are on the plant's clock (`options: time_unit`),
like every other setting but a biofilm's diffusivities (m²/d): on hours, `Q: 100`
is 100 m³/h and the `t` of an expression or a table is in hours. An influent
written on another clock says so with its own `time_unit`, and one whose values
are in other units lists them under `units` (`{Q: m3/h, T: degC, SNH: mg/L}`; not for a table,
whose columns are in the model's units). `to_spec` writes both whenever it needs
them, so a feed read from a table of daily data, or a pattern written per day,
keeps its meaning on an hourly plant:

```yaml
  feed: {kind: influent, model: asm1, series: data/feed.csv, time_unit: d}
```

An SBR's phases are a list with one mapping per phase, in `SBRPhase`'s own
field names, and its settling model a mapping that names its `kind`
(`interface` for `InterfaceSettling`, `layered` for `LayeredSettling`) and that
model's arguments. A field left out takes its default (`mixed: null` lets the
phase decide from `feed` and `kla`), and `to_spec` writes every field. The
`feed` mode is required (a flowsheet written before SBRs had one is refused,
naming the three modes), the holding volume's settings go with
`feed: storage`, and `waste_flow` goes with a phase that has `waste: true`:

```yaml
  sbr:
    kind: sbr
    model: asm1
    phases:
      - {name: fill, duration: 0.1, feed: true}
      - {name: react, duration: 0.3, kla: 240.0}
      - {name: settle, duration: 0.1, settle: true}
      - {name: decant, duration: 0.1, decant: true}
    settling: {kind: interface, v_settle: 400.0, area: 200.0}
    full_volume: 1000.0
    feed: storage
    feed_flow: 5000.0
    storage_volume: 600.0
    storage_initial_fraction: 0.5
    decant_flow: 5000.0
```

How the plant handles temperature is `options: temperature_model`. The default,
`algebraic`, takes each unit's outlet temperature as the flow-weighted mix of its
inlets, with no thermal storage. `heat_balance` gives every finite-volume unit
(other than a temperature-fixed digester) a first-order heat balance,
`V dT/dt = Q_in (T_in - T)`, so a tank's temperature lags and damps the
influent's, as the BSM2 protocol models it. It is the file's form of
`plant.set_temperature_model(HeatBalanceTemperature())`, and of
`build_bsm2(temperature_model=HeatBalanceTemperature())`:

```yaml
options: {time_unit: d, recycle_passes: 3, recycle_tol: 1.0e-08,
          recycle_max_passes: 100, temperature_model: heat_balance}
```

Reading a file checks it strictly: a misspelled setting (a phase's too, named by
its entry), a value of the wrong type or a model that is not listed is an error
that names where it is. Anything a file cannot express yet (array-valued
settings such as initial concentrations, a temperature model of your own)
raises a `SpecError` that names it rather than being left out.

`aquakin.plant.spec_fingerprint(spec)` gives a fingerprint of the plant a file
builds: its settings, wiring and the content of its models and influent tables,
but not its layout, labels or where its files sit. Record it beside a result to
tell later whether the result still matches the flowsheet.

## The project folder

A flowsheet and everything it reads sit in one folder, the *project*, with the
studies of it beside them:

```text
my_project/
├── flowsheet.yaml          the plant
├── aquakin.yaml            the project's settings (optional; below)
├── models/                 model files the flowsheet uses (shipped models stay in aquakin)
│   └── asm1_bsm2.yaml
├── data/                   influent tables
│   └── feed.csv
└── studies/
    └── effluent/           one study (below)
        ├── study.yaml      what to run
        ├── data.csv        observations, for a fit
        ├── run.yaml        the record of the last run
        ├── results/        its results
        ├── frozen.yaml     present while the study is frozen
        └── snapshot/       the frozen copy of the plant: flowsheet, models, data
```

`to_spec(path)` and the editor's **Save** copy a model or an influent table from
outside the folder into `models/` and `data/`, so the folder can be moved or
shared whole.

A project can start from a template, a benchmark plant that runs at once:
`aquakin.study.new_project("my_project", "bsm1")` copies BSM1's flowsheet and two
studies into the folder (`"bsm2"`: BSM2, with its sludge line and its 15 °C model
file): `steady`, the plant under its constant average influent, and
`dry_weather`, two weeks of the benchmark's dry-weather influent from that steady
state, fed from the study's own table (`influents:`, below). BSM1's table is the
benchmark's own series; BSM2's is synthesized to resemble it, so replace it with the
IWA file to compare with published figures. `project_templates()` lists
the templates. `new_project` never writes over a file that is already there.

## Studies

A *study* is one analysis of a flowsheet saved in the project with its results.
Each study is a folder under `studies/` with a `study.yaml` saying what to run:

```yaml
# studies/effluent/study.yaml
study:
  kind: simulate
  parameters: {asm1.muH: 5.0}          # changed from the flowsheet's
  influents: {feed: dry_weather.csv}   # fed from the study's table, not the flowsheet's feed
  initial_state: steady                # or default, or a named-state file
  time: {t_span: [0, 14], t_eval: {start: 0, stop: 14, num: 337}}
  streams: [effluent]                  # saved whole: flow, temperature, species
  states: all                          # each unit's state over time (or none, or [tank1, ...])
  boundaries: true                     # also the influents and the streams that leave the plant
  observables:
    - stream: effluent
      channels: [COD, TKN, NOx, TN, TSS]
```

```bash
aquakin study run studies/effluent      # writes results/ and run.yaml
aquakin study check studies/effluent    # fresh, stale (and why), damaged or failed
```

or `aquakin.study.run_study(path)` / `check_study(path)` from Python (the
commands are listed in [The command line](#the-command-line)). Every
result is keyed by name (parameters by `model.param`, states by unit and state
name, trajectories as CSV columns such as `effluent.SNH`), so results stay
readable after the flowsheet is reorganized. Each run also writes
`results/index.yaml`, which lists every result table with its columns (grouped
by stream), rows, time range and units (a unit's states also their phases, as
the unit declares them), so you can see what a run saved without opening them.

A simulation in time keeps everything its solve computed unless told
otherwise: every unit's state over time, one table per unit
(`results/states/<unit>.csv`, columns such as `tank1.SNH`), and the plant's
boundaries, the influents that enter it and the streams that leave it, beside
the streams it names. `states: none` or a list of units, and
`boundaries: false`, save less. A long run at a fine step can write hundreds of
megabytes, so `aquakin.study.estimate_results(path)` says how many rows,
columns and bytes a study will write before it runs, and warns above 200 MB with
what to save less of; the editor shows that warning when a run starts. The run
itself goes ahead whatever its size.

A study can feed an influent from a table of its own, leaving the flowsheet as
it is: `influents:` maps an influent unit of the flowsheet to a CSV table with a
`t` and a `Q` column, optionally `T`, and any of the model's species (as an
influent's `series` table reads). Studies of one flowsheet can then run it in dry
weather, in a storm, or on a year of measured flows. The table replaces the
whole feed: its `t` and `Q` are on the plant's clock (the flowsheet's
`options: time_unit`), whatever `time_unit` the flowsheet's feed was written
with, and it takes the place of a feed given as laboratory measurements
(`lab:`) too. The table is copied into the study when the study is created, and
a changed table makes the study stale.

The tables are CSV files. By default they use commas between fields and a
decimal point. A spreadsheet set up for a language whose decimal mark is a comma
(French, German, Spanish and many others) opens such a file as one column; for
it, set the project to write semicolons between fields and decimal commas, in
an `aquakin.yaml` beside the flowsheet:

```yaml
# aquakin.yaml
results:
  csv: excel-comma-decimal   # or standard (the default)
```

or with `aquakin.study.set_csv_style(project, "excel-comma-decimal")`, or the
Studies tab's **Results tables** choice in the editor. Every study of the project
writes its tables that way from its next run on; results already written keep
their style, and no study needs running again. aquakin reads either style back,
as it does a calibration's data table or an influent table saved from such a
spreadsheet.

A channel is a species, a
laboratory measurement (`COD`, `TKN`, `NOx`, `TN`, `TP`, `TSS`, `Q`, `T`) or a
weighted sum of your own; see
[A channel of your own](plant_calibration.md#a-channel-of-your-own).

Besides `simulate`, a study can be a `fisher` information of a sensor design, a
`calibrate` fit to observations, a `profile` likelihood of one parameter, a
`rank` of candidate sensor sets (the methods are described in
[Designing experiments](experiment_design.md)), or a `posterior` sample of a
calibration's uncertainty (below). A `calibrate`, `profile`, `fisher` or `design`
study can run a batch reactor instead of the flowsheet
([Studies of a batch reactor](reactor_studies.md)).
A fit reads its observations from a CSV table in the study folder, a `t` column
and one `<stream>.<channel>` column per measured channel. A column is read in
the unit the plant gives that channel (a species' concentration unit, the flow
unit for `Q`, kelvin for `T`, the unit its terms share for your own expression)
unless its header states another, `effluent.T [°C]` or `t [h]`, as
`Solution.to_csv` writes them: a stated unit is converted, and one of another
quantity is refused, as is a `T` column without one whose values can only be °C.
The fit also needs each channel's measurement error: `sigma`, one value for all
or one per channel in the unit of its column, or `estimate_sigma: true`:

```yaml
study:
  kind: calibrate
  free: [asm1.muH, asm1.KS]
  observables:
    - {stream: effluent, channels: [SNH, TSS]}
  data: data.csv          # columns t, effluent.SNH, effluent.TSS
  sigma: [0.2, 2.0]       # each channel's measurement error
  laplace: true
  use_priors: false       # true adds the priors the model declares
```

A `posterior` study draws from the posterior of a `calibrate` study's fit by
Markov chain Monte Carlo ([Sampling the posterior](fit_uncertainty.md#sampling-the-posterior)),
on that study's plant or reactor, data and settings. It names the calibrate
study of the same project, whose results must be fresh:

```yaml
study:
  kind: posterior
  fit: calibration        # the calibrate study, studies/calibration
  n_chains: 4
  n_draws: 1000
  n_warmup: 500
```

It writes every draw (`draws.csv`) and, per parameter, the optimum, mean,
standard deviation, 5 / 50 / 95 % quantiles, R-hat and effective sample size
(`posterior.yaml`). Check that every R-hat is below about 1.01 and the
effective sample sizes are large enough before using the draws; the editor
flags those that are not. The study goes stale when its calibrate study changes
or is run again; freezing it keeps a copy of that study, results included.

An `evaluate` study judges a simulation's plant the way `Plant.evaluate` does:
the effluent's flow-weighted averages and loads, the energy, the sludge, the
benchmark indices when asked for, the operating cost and carbon footprint with
their prices, and each limit, with the statistic a permit states. It names a
`simulate` study of the same project, whose results must be fresh. From a
simulation in time that saved every unit's state (`states: all`, the default)
the plant is rebuilt and evaluated whole; from one that did not, only the
streams it saved are: the effluent, the limits and the EQI, with a note that the
energy, the sludge and the cost need the states. A limit is then on a stream the
simulation saved (its outlets, or one in its `streams:`). Changing a limit or a
price reruns only the evaluation.

```yaml
study:
  kind: evaluate
  simulation: two-weeks   # the simulate study, studies/two-weeks
  window: [7, 14]         # leave out the start-up
  limits:
    - {stream: effluent, channel: TN, max: 10, basis: mean, period: 7}
    - {stream: effluent, channel: SNH, max: 4, basis: time_above, allowed: 0.05}
  costs: {energy_price: 0.12, sludge_disposal_price: 0.35, currency: CAD}
  aeration_system: {depth: 4.5}   # blowers' energy in place of the benchmark's
```

Its other settings are those of `EvaluationSettings`: `channels`, `indices`,
`grid_factor`, `do_saturation` and the digester's `digester_feed_T_C` and
`digester_T_C`; the editor's form gives each its help.

It writes every figure with its unit (`evaluation.yaml`, with what was left out
and why) and one row per limit (`compliance.csv`: the value, whether it was met
and by what margin). Like a posterior, it goes stale with its simulation, and
freezing it keeps a frozen copy of the simulation. [Judging a plant](plant_evaluation.md) walks
through an evaluation from Python and as a study.

A `scenarios` study runs the flowsheet under several named sets of parameter
values, or over a sweep of one or two parameters, evaluates each run as an
`evaluate` study would and sets them side by side in `comparison.csv`;
[Comparing scenarios](scenario_studies.md) walks through one.

A study's time integration takes the plant's default tolerances and step
settings unless its `integrator:` block gives others. A `simulate` or
`scenarios` study in time, and a `fisher`, `calibrate`, `profile` or `rank`
study, may give any of `rtol`, `atol`, `order` (3 or 5), `factormax`,
`dtmax`, `max_steps` (the step budget), `colored_jacobian` (`auto`, `true` or
`false`) and `reuse_jacobian`, the settings of `IntegratorConfig`. A study that
differentiates the solve (`calibrate`, `profile`, or a `fisher` or `rank` with
`sensitivity: reverse`) also takes `adjoint_max_steps`, the step buffer of its
gradient's discrete adjoint, and no `dtmax`: the adjoint sets its own steps.
A long run needs a larger step budget than the default 100 000:

```yaml
study:
  kind: simulate
  time: {t_span: [0, 609], t_eval: {start: 0, stop: 609, num: 58465}}
  streams: [effluent]
  integrator: {max_steps: 100000000}
```

A `fisher` or `rank` study with `sensitivity: forward` (the default) solves the
sensitivity with `Plant.solve_sensitivity`, which takes `rtol`, `atol`,
`factormax`, `dtmax` and `max_steps`. A steady state takes no integrator
settings, and a `posterior` or `evaluate` study runs with those of the study it
reads. A study of a batch reactor gives its own in its `reactor:` block.
Changing them makes a study's results stale.

A study follows the flowsheet: once a setting, a connection, a model or an influent
table it was run on changes, `check` reports it **stale** and says which of them changed,
not which setting inside it. A newer aquakin is noted but does not make a result stale;
read the changelog to decide whether to run it again. Running a study that has results replaces them only when asked
(`--replace`); `aquakin study copy` keeps a copy first. The new results take the old
ones' place only when the run succeeds: a run that fails or is cancelled leaves the
earlier results as they were, and `check` notes the attempt. A run also keeps what it
warned about (`warnings` in `run.yaml`): each different message once, at most ten of a
kind, then how many more there were. `check` prints them, an empty list means none, and
a study run before aquakin kept them reads as not recorded. Posterior and evaluate
studies do not repeat the warnings of the study they read, and `PlantSolution.save`
keeps none: the script shows them.

A study runs once at a time. While it runs, its folder holds `running.yaml` with when
the run started and how far it has got, so every program sees it: `check` and the editor
show the run's progress, a second run of the study (from the editor, the command line,
an AI assistant or a script) is refused, and so are freezing, unfreezing, editing,
renaming and deleting it. `aquakin study cancel` stops the run at its next checkpoint,
whatever started it. A run that crashes or is killed leaves no lock behind; the next run
starts as usual.

`aquakin study freeze` instead pins a study to a snapshot of its plant, a copy inside
the study folder of every model (shipped ones too, flattened) and influent table, so
later edits do not change what it runs. A later aquakin runs it with its own code, and
[may refuse an old one](upgrading.md#change-in-your-files). `aquakin study unfreeze
--discard-results` makes it follow the flowsheet again and deletes the results computed
on the snapshot. `aquakin study delete` removes no files: it moves the study to the
project's `trash/` folder, and moving it back restores it. A study that another names as
its source (a posterior's `fit:`, an evaluation's `simulation:`) cannot be deleted or
renamed until that one is changed.

From Python, `aquakin.study.create_study(project, name, settings)` and
`update_study(path, settings)` write a `study.yaml`, checking the settings as a run
would read them; `plant_choices(spec)` lists what a study of that flowsheet may name,
and `study_results(path)` reads a study's results back: the values of a steady state, an
analysis's summaries and tables, and the results index. Series in time, a calibration's
fitted channels and data, and a posterior's draws are read with `read_results(path,
table)`, which reads only the columns, time window (`t=(start, end)`) and every n-th row
asked for, or gives their statistics (`stats=True`: minimum, maximum, mean,
time-weighted mean, percentiles and final value, and for a stream that carries its flow,
each concentration's flow-weighted mean and mean load), so a long run is never read
whole to look at one channel. A run writes the statistics of every series it saved to
`results/statistics.yaml`, where `read_results` finds them for a whole table; a time
window or a stride computes them afresh. A stream a simulation in time did not save, the
return sludge or the flow between two tanks, is rebuilt from the unit states it did
save: `read_results(path, "stream:ras")` (by its name, or `"unit.port"`) gives its flow,
temperature and every species at the saved times, exactly as if the run had saved it.
That needs every unit's state saved, and the study fresh (or frozen), so the plant is
the one that ran.

A run from a script is saved the same way: `sol.save(folder)` writes the files a
simulation study writes (every unit's state, the plant's inlets and outlets, the streams
and measured channels named, the final state, the parameters, the index and the
statistics), and `aquakin.load_results(folder)` reads them back a slice at a time, as
`read_results` reads a study:

% skip: next "a BSM1 solve; save and load_results are checked by the saved-results tests"

```python
from aquakin.plant import PlantObservable

week = bsm1.solve((0.0, 7.0), t_eval=[i / 96 for i in range(673)])
week.save("runs/week", streams=["effluent"],
          observables=[PlantObservable("effluent", ("TN", "COD"))])
saved = aquakin.load_results("runs/week")
print(saved.tables)                  # streams, measured, states/tank1, ...
saved.read("measured", columns="effluent.TN", t=(6, 7))
saved.read("streams", columns="effluent.S*", stats=True)
```

Pass `params=` the vector the plant was solved with, if it was not the default: the
streams and channels are computed with it. A folder that already holds saved results is
refused rather than overwritten. `load_results` also opens a study's `results/` folder.

To chart channels of streams, `stream_chart` reads them from a solution or from saved
results alike and gives a `ChartSpec`, a plain description of the chart; `to_svg` draws
it as SVG and `draw` on matplotlib axes (the `plot` extra):

% skip: next "a BSM1 solve; the charts are checked by the plant chart tests"

```python
from aquakin.core.charts import draw, to_svg
from aquakin.plant import stream_chart

spec = stream_chart(week, ["feed", "effluent"], "SNH")   # one line per stream
svg = to_svg(spec)
ax = draw(stream_chart(saved, "effluent", ["TN"]))
```

`comparison_chart` puts one channel of one stream from several runs on one chart, a line
per run named as you name it (`comparison_chart({"base": week, "saved": saved},
"effluent", "TN")`); for studies, `aquakin.study.study_comparison` takes their folders.

## The flowsheet editor

```bash
pip install "aquakin[ui]"
aquakin-ui flowsheet.yaml
```

([Installing the editor without Python](installing_the_editor.md) covers a
computer without Python: one download or one pasted line.)

opens a flowsheet editor in a window of its own on the flowsheet saved above
(or an empty one, without a file), served on this machine only and only to the
page it opens: the page's address carries a secret made for this launch, and
the editor answers nothing else, so neither another program or user on the
computer nor a web page open in your browser can use it. Closing the window
stops it. With `--no-browser` it prints that address for you to open; a page
reloaded in the browser has lost its secret, so open the printed address again.
Drag
units from the palette, wire their ports, and edit each unit in a form generated
from its own documentation; aquakin builds each unit and then the whole plant as
you edit and lists any errors.

- **Open** and **Save** read and write the files described above. Save writes
  exactly what `plant.to_spec(path)` would, copying a model (with every file it
  `extends:`) or influent table from outside the project folder into it. Save
  refuses to overwrite a flowsheet that changed on disk since the window opened
  it, so two windows cannot silently undo each other's work.
- **New project** starts a project from a template (above): choose BSM1 or
  BSM2 and a folder (in the window, **Choose…** opens the computer's folder
  dialog). The template is copied there and its flowsheet opens, with its
  studies ready to run in the Studies tab. A folder that already
  holds one of the template's files is refused, and nothing is written.
- The editor follows the project folder as other programs change it (an
  [AI assistant](ai_assistants.md), a text editor, another window). When the
  open flowsheet's file changes, the editor shows the new version, keeping your
  view. If you have unsaved edits it asks first: discard them for the new
  version, or keep them (Save then refuses to write over the file; save under
  another name). When a study is added, edited or finishes, the Studies tab is
  updated.
- Opening another file while the flowsheet has unsaved edits asks first (save
  them, or discard them). **Undo** takes back the last edits: a removed unit or
  wire, a move, a new unit or wire, or an applied form. Delete removes the
  selected units and wires, and so does Backspace (the delete key of a Mac
  keyboard) while the canvas has the focus.
- Edits typed into a unit's form are applied when you select another unit, and
  a value that cannot be read is named under its field.
- With no unit selected, the **Plant** tab holds the settings of the whole
  plant (its `options:`): the time unit, the temperature model, and the
  recycle settings. A choice applies when picked and a number when you leave
  its field; an empty field keeps the default, and `none` for the recycle
  tolerance uses the fixed recycle passes instead.
- An influent's composition lists every species of its model, each with its
  unit; type a number or an expression of time for each species in the feed
  and leave the rest empty. Focusing a species shows its description, and a
  long list can be narrowed by typing part of a name.
- A chemical dosing unit's reagent is set in its form: choose the model it is
  written in first, then add each species it contains with its concentration.
- A sequencing batch reactor's phases are a table in its form: add a phase,
  move it up or down, or remove it. Its settling model is a choice of kind,
  after which that model's arguments appear.

The **Model** tab shows a model the flowsheet uses. Its **Parameter set** is the published
set the flowsheet loads it with, listed with the temperature its values hold at. The
flowsheet's own value for a parameter is shown under it, and **Drop it** removes it. A value
typed over it, or over the set's, takes its place. The field already holds the model file's
value: **Use the model's value** runs it. The set's value must convert to a unit you type.

The model's species, reactions and parameters can be edited. An error appears under a
field as you leave it, and an edited expression lists the names it uses. A rate naming a
parameter the model lacks offers to add it. **Add a reaction** and a reaction's delete
button add and remove reactions, **add a coefficient for** gives a reaction a
coefficient for any species, and emptying one removes it. Closing a species' chip
removes it with its coefficients and any named expression only it used; a name typed and
**Add** adds one, with a phase and units to check. Other blocks are edited in its YAML
file. **Matrix** shows the model as a Petersen matrix to edit cell by cell; hover an
outlined cell for why aquakin cannot read it. **Values** shows each coefficient's
number, as saved, at the parameter values the flowsheet runs it with.

**Apply** first loads and compiles the whole edited model, and writes nothing unless it
is valid. A model of the project is edited in its own file (written again without its
comments), holding only the changed fields when it `extends:` another: what it removes
from that model is listed under `remove:`, and a coefficient removed from one of its
reactions is written as `null`. A shipped model is never changed: Apply asks for a name
(`asm1_bsm1` for `asm1` in a flowsheet named BSM1, say), saves the edits as
`models/<name>.yaml`, which `extends:` it, and switches every unit that used it, saving
the flowsheet in the same step. Edits that add or remove species first list where the
flowsheet and its studies name one: a value kept only for a removed species (an
influent's concentration, a list's entry) is dropped, a translator that gives a new
species nothing is a warning, and what would change meaning (a sensor, a control law, a
translator, a study's settings or files) must be edited before saving; studies are never
rewritten.

**Simulate** saves the flowsheet, creates a study called `simulation` the first time
(`simulation_<file name>` for a file not named `flowsheet.yaml`, so each flowsheet in a
folder has its own), runs the plant to steady state, and shows a table of every stream
that leaves the plant: its flow, COD, TKN, NOx, TN and TSS, with every species under
*Flow and species* (temperatures in °C). To run in time instead, or to save other
streams, **Edit** the `simulation` study; a study that runs in time shows a chart per
channel of the stream you pick. From Python, `aquakin.study.simulation_study(spec)`
gives those settings.

The **Studies** tab lists the project's studies and their status (fresh, stale and why,
not run, failed, cancelled). From it you can run a study and watch its progress or
cancel it, including a run another program started; freeze, unfreeze, copy, rename or
delete it; and open **Results**: a simulation's streams, a Fisher study's standard
deviations, design criteria and information matrix, a ranking of sensor sets, a
calibration's fitted parameters with the data against the fit, or a profile's curve and
interval. What the run warned about is on the study's card and at the top of its
results. Running a study first saves the flowsheet's unsaved edits, so it runs what you
see (a frozen study runs its snapshot); a flowsheet that **Checks** reports as unable to build, such as one with a required setting missing, is not run. Replacing results, unfreezing, or deleting a
study with results asks first and offers to keep a copy. Tick **Don't ask again** to
replace results without the question from then on; the **Ask before replacing results**
switch at the top of the tab brings it back (the choice is kept in `aquakin/ui.json` in
your configuration folder). Unfreezing always asks. **Results tables** chooses the CSV
style the project's runs write (above); the style you choose last is also given to the
next project you set up a study in.

**New study** sets one up in a dialog: pick its kind, and the fields that kind uses
appear, with the plant's own streams, parameters and measurable channels to choose from;
**Edit** opens a study's settings in the same dialog. A row that gives a name twice, or only half of what it needs, is refused by name. The dialog writes the same
`study.yaml` you would write by hand, and a data table or saved state chosen from
elsewhere is copied into the study folder. A study set up in the editor follows the
flowsheet file that is open.

## The command line

Installing aquakin installs two commands:

| Command | What it does |
|---|---|
| `aquakin study run <study> [--replace]` | runs a study and writes its results; a study that has results is run again only with `--replace` |
| `aquakin study run <study> --json` | the same, reporting progress as JSON lines for a program that drives it; a line `cancel` on standard input, or closing it, stops the run at its next checkpoint |
| `aquakin study check <study>` | prints whether the results are fresh, stale (and why), not run, failed or cancelled, and the run in progress; exits with 0 when fresh or not run, 1 otherwise |
| `aquakin study cancel <study>` | stops the study's run at its next checkpoint, whichever program started it |
| `aquakin study freeze <study>` | pins the study to a snapshot of its plant |
| `aquakin study unfreeze <study> --discard-results` | makes it follow the flowsheet again and deletes its results |
| `aquakin study copy <study> <name>` | copies the study, results included, beside it under `<name>`, and prints the new folder |
| `aquakin study rename <study> <name>` | renames the study, results included, and prints its new folder |
| `aquakin study delete <study> [--discard-results]` | moves the study to the project's `trash/` folder and prints where; a study that has results needs `--discard-results` |
| `aquakin catalog` | prints every unit kind a flowsheet file may use, with its settings and ports, as JSON |
| `aquakin mcp [--allow-python]` | serves aquakin's tools to an AI assistant; `--allow-python` also lets it run Python scripts it writes (see [Using aquakin from an AI assistant](ai_assistants.md)) |
| `aquakin-ui [<flowsheet>] [--port <n>] [--browser \| --no-browser]` | opens the editor in a window of its own (in the browser where no window can be drawn); `--port` serves it on a fixed port (by default a free one), `--browser` opens it in the browser instead, and `--no-browser` only prints its address (with the launch's secret) |
| `aquakin-ui --install-launcher` | adds aquakin to this computer's applications (an app on macOS, Start menu and Desktop shortcuts on Windows, an applications-menu entry on Linux); the installers run it |

`<study>` is the study's folder, such as `studies/effluent`. A command that
fails exits with 2 and prints the reason.
