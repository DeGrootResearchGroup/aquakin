A project can write its study results for a spreadsheet whose decimal mark is a
comma: set `results: {csv: excel-comma-decimal}` in an `aquakin.yaml` beside the
flowsheet (or call `aquakin.study.set_csv_style`, or use **Results tables** in
the editor's Studies tab), and each run writes its CSV tables with semicolons
between fields and decimal commas. The editor gives the style chosen last to the
next project you set up a study in. aquakin reads tables in either style,
including calibration data and influent tables saved from such a spreadsheet,
and the `aquakin mcp` server gains `project_settings` and `set_csv_style`.
