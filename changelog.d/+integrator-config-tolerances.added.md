`IntegratorConfig` takes `rtol` and `atol`. Given, they replace the tolerances
of `Plant.solve`, `Plant.adjoint_trajectory` and `SolverSettings`, so a caller
that takes only an integrator, such as `calibrate_plant` or the reverse-mode
`plant_fisher_information`, can set the solve's tolerances.
