Second derivatives taken through a steady state (`Plant.steady_state` or
`aquakin.plant.steady.solve_steady_state`, for example with `jax.hessian` or a
`jax.grad` of a `jax.grad`) are now correct. They used to leave out how the
steady state itself moves with the parameters, so they came out wrong without
any error (half the true value on a one-tank example). First derivatives and
`steady_state_sensitivity` are unchanged.
