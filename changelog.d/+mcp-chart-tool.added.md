`aquakin mcp` has a `chart` tool: an AI assistant can now see a study's
results as pictures, with their numbers in words. It draws channels of streams
of a run in time on one chart, over a time window and with a permit limit, or
the charts the editor shows for a calibration, a profile and a posterior. The
`mcp` extra now brings matplotlib, which draws them as PNG. Without matplotlib,
the tool answers in SVG text. `aquakin.core.charts.to_png` draws any
`ChartSpec` as a PNG, and `summarize` describes one in words.
