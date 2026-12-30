Part of #1865: step 6

## Summary

`IntegratorConfig(reuse_jacobian=True)` keeps one state Jacobian over many steps instead of forming it at every one, and forms it again when a stage's iteration slows or fails. It is **off by default**, as the owner decided. With it off, every recorded result compared is bit-identical to the base.

**This PR also fixes a bug in `persistent_newton` (its own commit, test and changelog entry).** A plant solve, or a `DispersedFlowReactor` or `TanksInSeries` of 50 states or more, lost its coloured Jacobian with that setting: the solver is built twice, and the second build put a dense root finder in place of the coloured one. Such a solve gets faster and its results move by round-off.

What the option saves of a compiled solve's time, and what it costs (two independent measurements with the default `atol`):

| | `rtol=1e-6` (default) | `rtol=1e-4` |
|---|---|---|
| BSM1 | 11 %, 27 % | 37 %, 17 % |
| BSM2 | 27 %, 29 % | 47 %, 33 % |
| A²O | 47 %, 51 % | 53 %, 51 % |
| root mean square error | within about 15 % of the default's | can double (A²O: 0.26 to 0.59 tolerances) |

WWTP Holten (518 states, `rtol=1e-4`, `atol=1e-3`) saves about 60 %. A first solve, mostly compiling, takes as long as before.

## Things a reviewer should know

- The owner chose the name `reuse_jacobian`, and that it is off by default, knowing the figures above at the default tolerance and that the error can double at a loose one.
- **It works in** a reactor's `solve` and `plant.solve`, with events, every gradient route of those solves, calibration, and a study's `integrator:` block.
- **It is refused, with a message, by** `persistent_newton`, `solver=`, `order=5`, `forward_fast=True`, the low-memory adjoint (also in a reactor's `SolverSettings`) and a reactor's `solve_sensitivity`. The plant's sensitivity correctors do not take it. The fast loop and the correctors are step 7.
- **Its stages pass the root finder what diffrax passes**, so the test of an unsolved stage equation (#2148) applies to them. Without that the option gave 0 where 80 is right in that issue's problem, silently.
- **An old matrix only steers the iteration.** A stage must pass the convergence tests on its own equation. If the stages fail with a kept matrix, the step is tried again at the same size with a new one.
- **Limits, in the docs:** on Robertson's problem at `rtol=1e-8` the error reached 15 tolerances where the default's is below 1. A model without `clip_negative_states` whose rates run away does so at more tolerances than by default; #2265's warning reports every such run tried.
- **Gradients** use the exact Jacobian at each stage, and keep an absent organism's derivative at exactly zero (#2070).
- **Under `jax.vmap`** the Jacobian is formed at every step whatever the setting; the docs say to leave it off there.
- `StageChord.started` and `.jacobian` are split out, so the dense and coloured root finders share how an iteration starts.

## Testing

(fill in: unit and UI 6,777 passed on 55f7555d; integration, see README.md here)

Measured, not kept as tests because each takes many minutes or about 10 GB: BSM2 gradients within 4e-5 of central differences at `rtol=1e-4` and 3e-6 at 1e-6; Holten's stable adjoint within 7e-4 and 2e-4 (default 1e-3 and 5e-5). All 48 precipitation solves of #1687 finish in 19 s; by default 47 do, in 50 s. Fits, Fisher information and posteriors agree with the option on and off.

## Patch coverage

(fill in with scripts/patch_coverage.py; it was 100 % on an earlier head, 5f36b608)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
