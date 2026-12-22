---
paths:
  - "aquakin/integrate/finite_volume.py"
  - "aquakin/integrate/dispersed_flow.py"
  - "aquakin/integrate/banded.py"
---

# Rules — 1-D transport on the finite-volume core

## One finite-volume core

`integrate/finite_volume.py` is the only 1-D finite-volume implementation:
the grid (`Grid1D`), the face fluxes (diffusive, first-order upwind, limited
second-order upwind with its Green–Gauss gradient and van Albada slope) and
the divergence. A new 1-D transport operator composes these and builds only
its own boundary face values; do not write another flux, gradient or limiter
elsewhere, because two copies of a scheme drift. The biofilm operators
(`biofilm.py`, `biofilm_growth.py`) are built on it and must stay
bit-identical when it changes: keep the arithmetic order of `upwind_flux`,
`diffusive_flux` and `divergence`.

## The reaction term is `model.dCdt`

`DispersedFlowReactor` and `TanksInSeries` add transport to `model.dCdt(...)`
per cell; never `stoich.T @ rates`, which drops the negative-state clip and
the positivity limiter. A steady state differentiated through the implicit
function theorem must let `dCdt` evaluate the stoichiometry from the traced
parameters (no hoisted `stoich`), or a parameter-dependent coefficient loses
its derivative.

## The scheme

The advective face value is reconstructed from the upwind cell with the
Green–Gauss gradient and the van Albada slope with its constant
(`a = 2 g_C - b`, `b` the gradient toward the downwind node, `ε = atol / Δx`
per species), so the scheme is second order on smooth, monotone profiles and
does not oscillate at fronts; dispersion is the central difference. `ε` is read from the reactor's current
`atol` when a solve is built (`_face_fluxes`), never fixed at construction: the shared compiled solve is keyed on
that `atol`, so a scale it closes over from elsewhere reaches every reactor with that key. A slope
limiter used with the implicit solver must be differentiable at a = b = 0; one
with no constant is not, and Newton stalls on flat regions. `steady_state` and
`solve` share the fluxes, so they use the same `ε`. The axial reactors pass
`positive=True` (`positivity_bounded_increment`), because `ε` lets the
reconstruction undershoot by about `atol` and drain an empty cell below zero,
which `steady_state`'s non-negativity bound then cannot converge on. The bound
must leave an increment below half its cell's value unchanged, or a linear
invariant (A + B of A -> B) stops holding exactly. A steady stall at the bound
is fixed in the scheme, not by loosening `tol`. The inlet is Danckwerts (total flux `u C_in`) and the outlet zero
gradient. `TanksInSeries` is the same core with first-order upwind and no
dispersion, which is exactly `N` tanks in series: do not give it its own
right-hand side. A change to the scheme keeps the second-order convergence
test and the closed-form tests in `tests/integration/test_dispersed_flow.py`
passing unchanged.

## Probes and sensitivities read through one function

`at(x)` / `at(tank)` return a shallow copy carrying probe weights, and every
result an axial reactor returns (`solve`, `steady_state`, `solve_sensitivity`)
is read from the cell profile by `_read`, outside the compiled solve. So a probe
never recompiles, the outlet read stays bitwise `cells[:, -1]`, and `S` is
always aligned with `C`. A new output of these reactors goes through
`_read`; do not index the outlet cell directly.

## The coloured, banded implicit step

An axial reactor's `solve` runs on the flat `(n_cells * n_species,)` state, and
with `colored_jacobian` on (`"auto"`: at least `REACTOR_COLORED_MIN_STATES`) it
takes `colored_jacobian.colored_implicit_solver`. The pattern comes from
`jacobian_pattern` of the right-hand side, traced on argument shapes. It is
structural, so it holds for every state and parameter value, and it needs no
dense guard and no concrete inputs (it builds under an outer `jit` / `grad`).
The step matrix is factorized by `banded.linear_solver_for(pattern)`. Do not
hand-write a stencil pattern or a bandwidth: a new flux or limiter changes
both, and the trace follows it. A change that must keep results equal to the
dense solve's to round-off is checked by
`tests/integration/test_dispersed_flow.py::test_a_colored_solve_gives_the_dense_solves_profiles`.

`solve_sensitivity` traces the same pattern and hands it to the simultaneous
corrector (`SensitivityRequest.pattern`), gated separately by
`REACTOR_COLORED_SENSITIVITY_MIN_STATES`: its steps spend more outside the linear
algebra, so colouring pays only on a longer line. It then uses the corrector for
one parameter too. Pass the pattern through `SensitivityRequest.pattern` (lazy,
traced only when a solve compiles), not a new argument. The colouring is exact
only because every coupling block `L_j` lies inside `J`'s pattern.
`shared_factor=False` keeps the dense augmented solve.

`steady_state` (here and in `BiofilmReactor`) passes the condition fields to
`solve_steady_state` with the parameters, never closed over, so the IFT
derivative reaches them; its floor is `steady_scale_floor` of the start.
`steady_state` passes a `StructuredJacobian` of the same traced pattern as the
PTC `jac_fn`: the iterations and the IFT gradient then form `J` by colour and
solve block by block. Build it outside the jitted solve (the tracer evaluates
constants eagerly, which fails on tracers). Only a structural pattern may be a
`StructuredJacobian`: the IFT trusts it at every state, while a probed pattern
(the plant's) is a plain callable that the IFT ignores.

A reactor `steady_state` reports non-convergence through `report_steady_convergence`
(`integrate/_solution.py`): it warns, never raises, and puts `converged` / `iterations` /
`residual` on the result. Its `remedy=` never advises loosening `tol` for a stall at the bound.
