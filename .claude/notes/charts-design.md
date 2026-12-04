# Charts: one description in core, drawn for every front end

Status: **decided** (C1–C5 as recommended, owner's decision); steps 1–3
built (#1085, #1087, #1092) and step 4's `comparison_chart` (with the MCP
`compare` tool); `compliance_chart` waits for the `evaluate` study kind (#1036).
It answers the MCP usability gap "no charts" and covers most of "no scenario
comparison".

## What exists

| where | what | limits |
|---|---|---|
| core, `integrate/_solution.py` | `sol.plot(species)` on reactor and plant solutions (`plot_species`, matplotlib, the optional `plot` extra) | species of one solution; no streams or measured channels (TN, TSS, ...), no limits, no comparison |
| editor, `aquakin_ui/results.py` | its own SVG drawing: `line_chart`, `xy_chart`, ticks, hover targets, fit against data | the editor cannot import aquakin, so nothing else can use it; its own ticks, labels and units |
| MCP | none; the assistant gets numbers, or writes a matplotlib script with the opt-in script tool | |

Two chart implementations, and none for the assistant.

## Design

1. **`ChartSpec`**: a plain description of a chart in core, no dependencies.
   It holds:
   - the series, each with x and y values, a label, a unit and an axis;
   - the axis titles with their units;
   - reference lines (a permit limit) and shaded spans (the worst period);
   - the kind: time series, x–y or bar.

   It is plain data, so it goes to JSON for the worker and the MCP.
2. **Builders make specs; they hold the domain knowledge.** Each reads a
   `PlantSolution` in memory or a saved study through `read_results`; both are
   turned into one table first, so the two paths share one builder.
   - `stream_chart`: channels of one or more streams over time, units from
     `plant_units`, BOD by `derived_BOD`.
   - `compliance_chart`: one limit's series, the limit line, the period means
     as steps and the worst period shaded; the numbers come from
     `check_limit` (`plant/performance.py`), never recomputed.
   - `comparison_chart`: one channel across several solutions or studies.
   - `fit_chart`: model against data (the editor's `xy_chart` role).
3. **Renderers draw a spec and know nothing of wastewater.**
   - SVG, pure Python: the editor's drawing code moves into core.
   - matplotlib (`plot` extra): notebooks, PNG and PDF. `sol.plot` becomes
     `stream_chart` drawn by it, giving the same figure.
4. **Front ends.**
   - The editor asks the worker for a chart and shows the SVG it returns. Its
     own drawing code is deleted; it still never imports aquakin, because the
     worker draws.
   - The MCP has a `chart` tool (study, streams / channels, optional limit
     and window). It returns a PNG the assistant can see, with a short text
     summary.

## Decisions (owner's, all as recommended)

| | decision | options | chosen |
|---|---|---|---|
| C1 | where the editor's charts are drawn | (a) the worker sends SVG drawn in core; (b) the worker sends the spec and the editor keeps drawing | **(a)**: one renderer, so the editor, MCP and docs agree; hover stays as CSS in the SVG |
| C2 | what the MCP returns | (a) PNG through matplotlib; (b) SVG text; (c) the spec as JSON | **(a)**, with **(b)** when matplotlib is not installed; matplotlib joins the `mcp` extra (an optional extra's dependency, not a runtime one) |
| C3 | saved charts | (a) none, charts on request; (b) a `charts:` block in a study or project | **(a)** first: a saved chart is a stored format, worth deciding once real requests show what is wanted |
| C4 | interactivity in the editor | static SVG with hover; a JS charting library | **static SVG**: a library is a new editor dependency and a second renderer |
| C5 | first chart kinds | stream time series, compliance, comparison, fit; later DO profile along a tank train, sensitivity tornado, mass-balance Sankey | **the first four**; compliance after the `evaluate` study kind (#1036 step 3) |

## Order (a PR each)

1. Core: `ChartSpec`, the SVG renderer moved out of `aquakin_ui/results.py`,
   the matplotlib renderer, `stream_chart`; `sol.plot` rebuilt on them with the
   same figure.
2. Editor: show the worker's SVG; its drawing code removed. A refactor,
   checked against the SVG the editor draws today.
3. MCP: the `chart` tool.
4. `comparison_chart`, and `compliance_chart` once the `evaluate` study kind
   exists.
