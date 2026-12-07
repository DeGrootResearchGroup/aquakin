# Scenario and sweep studies (#1102)

Status: **decided** (owner's decisions of 2026-12-06, as recommended): one
study with many runs; one kind for steady and dynamic runs; a failed scenario
is recorded and the others still run. Follows the study results layout (#1035,
`.claude/notes/results-files-design.md`) and the evaluation (#1036,
`.claude/notes/indices-compliance-design.md`).

## The question

"What if the DO setpoint were 1.5 instead of 2?", "what about a winter
temperature?", "how does the effluent TN move with the SRT?". Today a
practitioner copies the flowsheet, edits each copy and runs a simulate study
per copy, then compares them with `study_comparison`, which draws runs that
exist but cannot create them. In Python the same is a loop over
`plant.parameter_values(...)`, as `examples/plant_parameter_override.py` does.

## Decisions

- **S1. One study with many runs** (owner's decision). A `scenarios` study runs
  one flowsheet under several sets of parameter overrides and keeps every run
  in its own `results/`. Staleness, `run.yaml`, `results.partial/`, the run
  lock, freezing, copying and `replace` are the per-study machinery as it is;
  the comparison table and the runs it describes are written by one run, so
  they cannot disagree. The cost: an `evaluate` study cannot read one scenario
  (the scenarios study evaluates its scenarios itself, through the same
  `saved_simulation`), and the results are N simulations' worth of disk.
- **S2. One kind for steady and dynamic runs** (owner's decision): `time`
  decides, exactly as in `simulate`. The writer and the evaluation already
  branch on it.
- **S3. A failed scenario is recorded, the rest still run** (owner's
  decision): a sweep is often run to find where the plant stops converging. The
  run succeeds when at least one scenario succeeds; when none does it fails,
  as any study run does. A cancel stops the whole run (no results are kept,
  as for any cancelled run).
- **S4. Overrides are plant parameters only**: `"<unit>.<setting>"`,
  `"<model>.<param>"`, `"<influent>.T_offset"`, sizes of units built with
  `size_parameters: true` (#1083). A structural change (a second anoxic tank,
  another recycle) is out of scope: it is two flowsheets, each with a simulate
  study, compared with `study_comparison`. The docs page says so.
- **S5. Every scenario starts from the study's `initial_state`**, worked out
  with that scenario's parameters (`steady` is the steady state at them), so
  scenarios are independent of their order. Warm-starting a steady sweep from
  its neighbour is left out of the first version.
- **S6. The plant is built once per run**: parameters are runtime arguments of
  the compiled solve, so N scenarios compile once.

## The study file

```yaml
study:
  kind: scenarios
  parameters: {...}            # changes made for every scenario, as in any study
  scenarios:                   # named sets of overrides, on top of `parameters`
    baseline: {}
    low_DO: {"ASU3.DO_setpoint": 1.5}
    winter: {"influent.T_offset": -8}
  # or, in place of scenarios, one or two parameters over values (two: their grid)
  sweep:
    ASU3.DO_setpoint: [1.0, 1.5, 2.0]
    ASU5.V: {start: 1000, stop: 2000, num: 5}
  time: ...                    # as in simulate: none means the steady state
  streams / states / boundaries / observables     # as in simulate
  limits / costs / window / indices / ...         # the evaluation's settings, for every run
```

- Exactly one of `scenarios` and `sweep`. A scenario's name is a folder name
  (letters, digits, `_`, `-`, `.`). A sweep point's name is its values joined
  by `,` (`1.5` or `1.5,1250.0`), written with `repr`.
- Every override is checked against the plant before anything runs, through
  `plant.parameter_values`, so a misspelt parameter fails the run at once with
  the plant's "did you mean" message.

## Results

```
results/
  index.yaml
  scenarios.yaml               # per scenario: its overrides, outcome, error; the figures' units
  comparison.csv               # one row per scenario: its parameters and figures
  scenarios/<name>/            # a simulate study's results folder, as written by it
```

- Each `scenarios/<name>/` is written by the simulate runner, so it holds
  exactly what a simulate study with those settings would (`parameters.yaml`,
  `final_state.yaml`, the streams, the states, its own `index.yaml` and
  `statistics.yaml`), and reads back through the one reader.
- `scenarios.yaml` is the record a front end lists: the scenario names in the
  study's order, each with its overrides (sweep values included), `outcome`
  (`finished` / `failed`) and `error`.
- Each run is evaluated with the study's evaluation settings, as an evaluate
  study evaluates a simulation (`evaluator`), and its `evaluation.yaml` and
  `compliance.csv` are written in its folder. A window or a time-based limit on
  steady runs is refused when the study is read; an evaluation refused for a
  run (a limit on a stream the runs do not save) fails the study, since the
  same settings would refuse every run.
- `comparison.csv` holds one row per scenario: `scenario`, `outcome`, the
  value of every parameter any scenario overrides (a baseline's own value
  included), then every figure of the evaluation (`evaluation_figures`: the
  effluent means and loads, each number of the energy, sludge, digester,
  dosing, indices, cost and carbon sections, `limit_<i>` with
  `limit_<i>.passed`, and `compliant`). There is no setting to choose the
  figures: all are written, and a reader picks columns. A failed scenario's
  figures are empty. The units of the figures are in `scenarios.yaml`
  (`units`), so the table stays plain.

## Charts

- `chart_specs(study, stream, channels)` on a scenarios study run in time gives
  a chart per channel with a series per finished run (`comparison_chart`, the
  chart `study_comparison` draws across simulate studies), so a stream is
  charted across the scenarios as across separate studies.
- Without a stream, a sweep charts figures of `comparison.csv` against its
  first swept parameter (`sweep_chart`, an `xy` chart), a series per value of
  the second when there are two, points in order of the swept value and a
  failed run's point left out; a limit's figure carries the limit as a line.
  `channels` names the figures (default: each effluent mean and each limit's
  value), so the editor's no-argument request gets these. Named scenarios
  given no stream chart nothing: their figures are a table.

## The editor

- The results view shows the record, then the comparison turned on its side
  (a row per parameter and figure with its unit, a column per run), the
  sweep's charts as the worker drew them, and for runs in time the stream and
  channels picker a simulation has, charting across the runs.
  `study_results` gives `run_index` (the first finished run's index) for the
  picker, since the study's own index has no series.

## The assistant

- The `chart` tool sends a scenarios study's one stream and channels to
  `scenarios_charts` (with its time window, and the limit drawn on each), and
  its `which` to `chart_specs` as the sweep's figures; `compare` stays for
  simulate studies (a structural change is a study per flowsheet).
- `query_results` and `mass_balance` pass `scenario` through to
  `read_results` and `study_mass_balance`.

## The docs page

- `docs/scenario_studies.md` (the Simulation section): named scenarios, a
  sweep, runs in time, and the structural-change route: a second flowsheet
  file named by a simulate study's `flowsheet:`, compared with
  `study_comparison`. Its numbers are checked by the page's hidden blocks.

## Steps

1. The kind: schema, runner (the simulate writer per scenario), `scenarios.yaml`,
   staleness and freezing, the registries, the form and the editor dialog's rows,
   reading the results (`study_results`, `read_results(..., scenario=)`), the
   editor's results view.
2. The evaluation's figures and compliance per scenario, as `comparison.csv`.
3. Charts: a run in time's stream channel across scenarios (`comparison_chart`)
   and, for a sweep, a figure against the swept parameter.
4. The editor: the comparison table and charts in the results view.
5. The assistant: the MCP tools and guide.
6. The docs page, with the structural-change route.
