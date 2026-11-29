Calibration checks now agree between the reactor and plant entry points.
`plant.calibrate(observation_units=...)` accepts measured channels: `Q` is in
m³ per the plant's time unit, `T` in K, `COD`, `TKN`, `NOx`, `TN` and `TP` in
g/m³, and a measure expression in the unit its terms share (it used to refuse
them as having no unit). `plant.calibrate` honours `diff.mode` and
`diff.check_finite` as `aquakin.calibrate` does, and refuses
`mode="forward", method="stable"` with advice for a fit. A plant fit refuses
negative observation times, as a reactor fit does. `profile_likelihood` and
`plant_profile_likelihood` refuse `OptimizerConfig(n_starts=0)` up front instead
of returning a profile of NaN, and `profile_likelihood` now takes `time_unit=`
and `diff=` for its inner fits. `fit()` refuses a NaN observation with a message
naming it, instead of failing in the linear solver; use `calibrate`, which masks
missing data. `calibrate` accepts an empty transform as "use the model's", as
the plant fit and the Fisher information already did.
`plant.calibrate`, `plant_fisher_information` and `plant_profile_likelihood`
given a kinetic-only `params` (shorter than `plant.parameter_names()`) now pad
it with the flow setpoints' defaults, so a free or profiled setpoint is fitted;
it used to stay at its start, or read the last kinetic parameter, silently.
