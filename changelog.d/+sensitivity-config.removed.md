`BatchReactor`, `PlugFlowReactor` and `BiofilmReactor`'s `solve_sensitivity`
no longer take `sens_rtol`, `sens_atol`, `param_scale` or `shared_factor`.
They take them as `options=aquakin.SensitivityConfig(rtol=..., atol=...,
param_scale=..., shared_factor=...)`, as `DispersedFlowReactor` and
`TanksInSeries` do, so every reactor's sensitivity solve is configured the same
way. A call that still passes one of the old keywords raises a `TypeError`:
move it into a `SensitivityConfig` (`sens_rtol` becomes `rtol`, `sens_atol`
becomes `atol`). `forward_sensitivity` passes `options=` through. The defaults
are unchanged.
