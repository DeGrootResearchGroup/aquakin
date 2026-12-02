Each study run writes `results/index.yaml`, listing every result table with its
columns (grouped by stream), rows, time range and units. The new
`aquakin.study.read_results(path, table, columns=, t=, every=, stats=)` reads
just the columns, time window and rows you ask for, or their statistics
(minimum, maximum, mean, time-weighted mean, percentiles, final value). The
`aquakin mcp` server gains `query_results`, which an AI assistant uses to read a
series without loading the whole run.
