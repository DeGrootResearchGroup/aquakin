`BiofilmReactor.steady_state` now warns (`RuntimeWarning`) when its iteration
stops without reaching `rtol`, giving the iteration count and residual. Such a
result is the last iterate, not a steady profile; raise `newton_steps`, give a
closer `C0`, or integrate forward first with `warmup=`. The result's
`converged` flag still says the same thing, and under an outer `jit` / `grad`
trace, where no warning can be raised, it is the only signal.
