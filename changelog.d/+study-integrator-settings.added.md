A `simulate`, `scenarios`, `fisher`, `calibrate`, `profile` or `rank` study of a
flowsheet takes an `integrator:` block: the tolerances `rtol` and `atol`,
`order`, `factormax`, `dtmax`, `max_steps` and `colored_jacobian` and, where the
study differentiates the solve, `adjoint_max_steps`. A long dynamic run can now
raise its step budget (`integrator: {max_steps: 100000000}`). Changing the
settings makes the results stale; a study without them keeps its fingerprint.
