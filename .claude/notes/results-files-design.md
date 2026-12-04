# Study results as files: design proposal (2026-12-01)

Status: D1–D6 decided (at the end); steps 1–5 implemented (see Order). Builds
on `.claude/notes/studies-design.md`.

## The problem

A user who is not writing Python gets numbers out of aquakin only through a
study, and a study saves less than it computed:

- A dynamic `simulate` saves only the streams the user listed (`streams:`,
  default none) and the measured channels (`observables:`). **Unit states over
  time are never written**: only `final_state.yaml`, one instant. A clarifier's
  layer profile, a digester's internals or a biofilm are lost unless a script
  reruns the solve.
- Units are not in the files; `study_results` rebuilds them from the plant when
  it reads, so a CSV opened in a spreadsheet has none.
- Nothing summarizes a series (mean, 95th percentile, time above a limit), and
  no performance indices are written (EQI, OCI, energy, sludge, GHG, mass
  balance: `plant/metrics.py`, `bsm/evaluation.py`, `balance.py`, `ghg.py`,
  `cost.py` are Python-only).
- `study_results` returns **every saved value in one reply**, to the editor and
  to the MCP tool alike. A long dynamic run floods an assistant's context and
  makes the editor load the whole run to draw one line.
- A Python user has `PlantSolution.to_csv(unit)` and `Solution.to_csv()` but no
  way to save a run in the layout a study uses, so the two are read differently.

## Measurements behind the format choice

Plant sizes from `Plant.from_spec(...).named_state`: BSM1 (`examples/projects/bsm1`)
**145 states** (5 tanks × 13, clarifier 80); BSM2 (`examples/projects/bsm2`)
**188** (primary 14, 5 tanks × 13, settler 80, digester 29).

Synthetic benchmark, 58,465 rows (609 d at 15 min) × 480 float64 columns, values
with full mantissas as a solver writes them (scratch script, numpy 2 / pyarrow 26):

| format | size | write | read one column |
|---|---|---|---|
| CSV, `repr` (today's `write_trajectory`) | 520 MB | 20.8 s | 2.6 s (pandas, `usecols`) |
| CSV, 7 significant digits | 250 MB | — | — |
| Parquet, zstd | 262 MB | 2.5 s | 0.02 s |
| Parquet, snappy | 280 MB | 2.1 s | 0.01 s |
| `.npz`, compressed | 208 MB | 10.5 s | 0.006 s |

**Full-precision solver output does not compress** (raw float64 is 224 MB here):
a binary format halves the size, it does not cut it tenfold. Size is set by
*rows × columns written*, so the levers are the save interval and what is
saved, not the container. What a columnar format buys is read and write speed.
pyarrow installs at 166 MB.

Typical sizes in today's CSV (~19 bytes a value):

| run | rows | all unit states |
|---|---|---|
| BSM1, 14 d at 15 min | 1,345 | ~4 MB |
| BSM2, 1 y at 15 min | 35,040 | ~125 MB |
| BSM2, 609 d at 15 min | 58,465 | ~210 MB |

## Principles

1. **One writer, one reader, every front end.** The study runner, a Python
   user's `save`, the editor, the CLI and the MCP tools all go through one
   module (`aquakin/utils/result_files.py` plus a new results reader). Nothing
   writes or parses a results file a second way.
2. **An index first.** Every results folder has a small `index.yaml` that
   describes each table: its columns, their units, row count, time range and
   unit. A reader (person, editor, assistant) reads the index, then asks for
   the slice it needs.
3. **Summaries are written, not recomputed by each reader.** Statistics and
   indices are computed once at run time, where the plant is at hand (units,
   flows, models), and saved.
4. **Keyed by name, lossless by default** (the existing rule): parameters as
   `<model>.<param>`, columns as `<stream>.<channel>` / `<unit>.<state>`.
5. **Keep the existing file names.** Old studies read as before; their index is
   built on the fly when absent.

## Proposed layout

```
results/
  index.yaml          NEW  every table: file, columns, units, rows, t range, time unit, bytes
  statistics.yaml     NEW  per saved channel: min, max, mean, time-weighted mean, p05/p50/p95, final;
                           per stream: flow-weighted concentrations, loads; (later) indices, limits
  streams.csv         as today: the named streams, now with every plant inlet and outlet by default
  measured.csv        as today
  states/<unit>.csv   NEW  each unit's full state over time (one file per unit, D1)
  final_state.yaml    as today
  parameters.yaml     as today
```

- **States are split per unit.** A unit is what someone looks at (a tank, the
  settler profile), a reader opens one 13- or 80-column file instead of all of
  them, and each opens in a spreadsheet.
- **Units travel with the data**: in `index.yaml`, not in column headers, so the
  columns stay `<stream>.<channel>` and today's readers keep working.
- **Steady state** writes every stream (one row each; small) as well as the
  named ones, and `final_state.yaml`.
- **Other kinds** get an `index.yaml` and keep their files. `calibrate` also
  writes the fitted channels on a fine grid (today only at the data times), so a
  fit can be plotted against its data without a rerun.

## Reading results

One library function, used by all:

```python
aquakin.study.read_results(
    path, table=None,           # None: the index only
    columns=None,               # names or glob patterns ("effluent.*", "settler.X_*")
    t=None,                     # (start, end) in the study's time unit
    every=None,                 # keep every n-th row, or a resampling interval
    stats=False,                # statistics of the selection instead of its values
    max_values=None,            # refuse (with the size and a hint) above this
)
```

- **`study_results` changes** (owner's decision, D5) to return everything
  without a time or draw axis: the index, steady-state values, fit
  and Fisher summaries, matrices, ranking and profile tables, posterior
  statistics. Time series (simulation, a calibration's fitted curves and its
  data) and posterior draws come only from `read_results`; the editor requests
  what a chart plots, through a new worker command. It is a public function, so
  the change gets a `changed` changelog fragment pointing scripts at
  `read_results`.
- **MCP**: `study_results` (the index, summaries and steady values), and `query_results` wrapping
  `read_results` with a default `max_values` (about 2,000), whose refusal tells
  the assistant how to narrow the request.
- **CLI**: `aquakin study show <path> [--table] [--columns] [--stats]`, for
  people at a terminal.
- **Python**: `PlantSolution.save(folder, streams=, observables=)` and
  `aquakin.load_results(folder)`, through the same writer and reader, so a
  script's results are a study's results.

## CSV style (owner's decision, 2026-12-01)

Where the decimal mark is a comma (French Canadian, most of Europe), Excel
opens a `,`-separated file as one column, and a `;`-separated file with `.`
decimals reads its numbers as text or dates. So the style is a **named
choice**, setting the field separator and the decimal mark together:

| style | separator | decimal mark |
|---|---|---|
| `standard` (default) | `,` | `.` |
| `excel-comma-decimal` | `;` | `,` |

- **A per-project setting**, in a new project file `<project>/aquakin.yaml`
  (`results: {csv: <style>}`): every program that runs a study (editor, CLI,
  MCP) knows the project folder, and everyone sharing the project gets the same
  files. A project without the file or the key writes `standard`.
- **The user's preference seeds new projects.** The editor's preferences
  (`aquakin_ui/settings.py`, `ui.json`) hold a default style, written into
  `aquakin.yaml` when the editor creates a project. The preference is never
  read at run time, so a run gives the same files whichever program starts it,
  and `aquakin` reads no `aquakin_ui` file. The MCP and the CLI set the project
  setting directly.
- **Reading never depends on the setting.** Each CSV's style is recorded in
  `index.yaml`, and the reader uses it; a CSV without an index entry (an older
  study, a user's data table) has its style detected. Calibration `data:` and
  influent tables may be in either style.
- **Changing the style never makes a study stale** (it is not one of the run's
  inputs) and rewrites no existing results; the next run writes the new style.
- Lossless either way: `repr`, with `,` for `.` in `excel-comma-decimal`.
- The writer and the reader also stop holding the whole table as Python
  strings (`_write_csv` builds the file in a `StringIO`, `read_trajectory`
  parses every row into lists): that, more than the size, is what makes a
  large CSV hurt.

## Size control

- The save interval is the study's `time` (today's `t_eval`); the form says it
  sets the file size.
- `create_study` / `update_study` return an **estimated size** (rows × columns
  × bytes per value), and the editor and the MCP show it before a run. Above a
  200 MB the reply warns (owner's decision, D2); the run is not refused.
- A `save:` setting on `simulate` chooses `states: all | none | [units]` and
  `streams:`. By default (owner's decision, D2) a dynamic run saves **every
  unit's state** and the plant's inlets and outlets, as well as the streams
  named; `states: none` restores today's behaviour.

## Indices and compliance (separate design)

`statistics.yaml` reserved `indices:` and `limits:` sections (dropped by #1036's
E7: an `evaluate` study holds them). Filling them needed
a plant to declare roles (effluent, influent, waste, aerated tanks): the BSM
evaluators take those as ports with BSM defaults. That is its own design
(a `limits:` setting on a stream; an `evaluation:` block naming the roles),
written next, and plugs into this layout without changing it.

## Decisions for the owner

| | decision | options | recommendation |
|---|---|---|---|
| D1 | format of the full state record | (a) CSV per unit, the existing writer: no dependency, opens in a spreadsheet, ~2× Parquet's size; (b) Parquet: 2× smaller, 100× faster to read one column, needs pyarrow (166 MB) as a dependency or an extra (an extra means two formats for one file); (c) `.npz`: no dependency, fast, but Python-only | **Decided: (a)**, with the CSV style above (per project, seeded from the user's preference, read from the index). The format stays behind `result_files`, so a change to (b) later is one module. |
| D2 | what a dynamic `simulate` saves by default, and the warning threshold | all unit states, or none unless asked | **Decided: all unit states**, plus plant inlets and outlets; warn above **200 MB** estimated |
| D3 | precision | lossless `repr` (the existing rule, bit-for-bit) or 7 significant digits (half the size) | **Decided: lossless for every file**, report tables included (one rule); it is what makes a reloaded state reproduce a run and a rerun compare exactly |
| D4 | every internal stream over time | write all, or named + inlets/outlets and rebuild others from the states | **Decided: named + inlets/outlets.** `read_results` computes any other stream on request from the saved states, `parameters.yaml` and the influent at the saved times, by rebuilding the plant; only for a **fresh or frozen** study (a frozen one from its snapshot). A stale study is refused with the reason, never answered from a plant that is not the one that ran. A stream wanted on disk is added to `streams:`. |
| D5 | `study_results` stops returning series | editor and MCP fetch them on demand | **Decided: yes**, everything without a time or draw axis stays in the reply; series and draws only through `read_results` (the editor's charts, the MCP's `query_results`) |
| D6 | indices and compliance | in this change, or a design of their own | **Decided: their own design**, started after this one; `statistics.yaml` reserves `indices:` and `limits:` for it |

## Order

1. **Done.** `index.yaml` and `read_results` (+ `study_results` without series; editor
   fetch; MCP `query_results`). Old studies get an index built on read. The
   CSV reader and writer stop holding the table as Python strings.
2. **Done.** The CSV style (`aquakin.yaml`, the editor's default, detection on read).
   The preference seeds a project when the editor creates its first study there
   (the editor has no "new project"), and the Studies tab's choice updates it.
3. **3a done.** `states/<unit>.csv` (`states: all | none | [units]`) and the
   outlets and influents (`boundaries: true`) by default; `estimate_results`,
   warning above 200 MB (the editor when a run starts, an MCP tool).
   **3b done:** internal streams rebuilt on request (`read_results(path, "stream:<name>")`).
4. **Done.** `statistics.yaml` (a Fisher study already writes a `summary.yaml`, so the
   name `summary.yaml` is taken): every saved series in time (any kind), with
   `flow_weighted` means and mean `load`s for a stream that carries `Q` (a
   concentration is a channel in `…/m³`). `read_results(stats=True)` reads it
   for a whole table and recomputes for a window; `study_results` does not
   include it (a BSM2 run's states are ~1,500 numbers). It holds no `indices:`
   or `limits:` (#1036 E7: an `evaluate` study writes them).
5. **Done.** `PlantSolution.save` / `load_results` through the same writer and
   reader (`aquakin/plant/saved/`, moved there from `aquakin/study/` so the
   plant layer can write; a study's run in time saves byte for byte what
   `save` does). `load_results` returns a `SavedResults` reader (owner's
   choice over a rebuilt `PlantSolution`): its index, `read(...)`,
   `final_state`, `parameters`; it needs no plant, and opens a study's
   `results/` too.
6. The indices and compliance design (its own issue).
