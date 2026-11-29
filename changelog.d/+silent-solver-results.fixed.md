Three results that could be silently wrong now say so.
`register_rate_function` refuses a second function whose `KIND` another
registered function already uses; before, the two shared one batched kernel, so
a model could get the other function's rates from `rates()` and the solves.
`BiofilmReactor.steady_state` reports `converged`, `iterations` and `residual`
on its result, as `Plant.steady_state` does, so a run that stopped at
`newton_steps` is no longer mistaken for a steady profile. `Plant.solve` and
`BiofilmReactor.solve` now warn, as `BatchReactor.solve` already did, when a
`dtmax` cap is combined with `time_unit=`: `dtmax` stays in the native time
unit.
