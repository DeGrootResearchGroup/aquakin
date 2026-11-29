`TakacsClarifier` refuses an `area` or `height` that is not a positive finite
number, as every other unit does for its sizes. `PlantSolution.plot` given an
unknown unit raises the hinted `UnknownUnitError` instead of a bare `KeyError`,
and neither `plot` leaves an empty figure behind when a name is unknown.
Switching a solved plant's temperature model with `set_temperature_model` now
gives the same results as a plant built with that model: a plant solved under
`HeatBalanceTemperature` and then switched to `AlgebraicTemperature` used to
keep a recycle temperature map frozen at its initial state.
`plant.activated_sludge_reactors()` counts only aerated reactor units (CSTR,
MBR, IFAS), not any unit that happens to have an `aeration` attribute.
