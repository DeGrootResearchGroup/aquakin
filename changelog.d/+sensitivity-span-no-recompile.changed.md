A reactor's `solve_sensitivity` (batch, plug-flow and biofilm) no longer
recompiles when only the time span changes: after the first solve with a given
`t_eval` shape, solving to a new end time reuses the compiled program, as
`solve` already did. A sweep over durations, or a Fisher information to a new
last sample, compiles once instead of once per span.
