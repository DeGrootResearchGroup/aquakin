`aquakin.study.study_results` no longer returns time series: a simulation's
values in time, a calibration's `fitted` and `data` channels and a posterior's
draws are read with `aquakin.study.read_results`. Its reply now carries the
results `index` instead. Scripts that read `results["streams"]`,
`results["measured"]`, `results["t"]`, `results["fitted"]` or `results["data"]`
from a run in time should call `read_results(path, "streams")` (or
`"measured"`, `"fitted"`, `"data"`) instead. Steady-state values, summaries
and tables are returned as before.
