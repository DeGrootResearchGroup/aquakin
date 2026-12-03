A study run in time now writes `results/statistics.yaml`: for every series it
saved (streams, measured channels, unit states, fitted curves), the minimum,
maximum, mean, time-weighted mean, 5th / 50th / 95th percentiles and final
value, and for each stream that carries its flow, each concentration's
flow-weighted mean and mean load (in mass per time, such as `g_N/d`).
Temperatures are in °C. `read_results(path, table, stats=True)` gives the
same figures, read from that file for a whole table and computed afresh for a
time window or a stride, so a summary of a long run no longer reads its
tables; the `aquakin mcp` `query_results` tool gives them too.
