A `simulate`, `scenarios`, `fisher`, `calibrate`, `profile` or `rank` study of a
flowsheet takes an `integrator:` block: `order`, `factormax`, `dtmax`,
`max_steps` and `colored_jacobian`, the tolerances `rtol` and `atol` (not for a
`calibrate` or `profile` study, whose fit keeps the default ones) and, where the
study differentiates the solve, `adjoint_max_steps`. A long dynamic run can now
raise its step budget (`integrator: {max_steps: 100000000}`). Changing the
settings makes the results stale; a study without them keeps its fingerprint.
