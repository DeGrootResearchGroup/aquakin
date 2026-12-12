---
paths:
  - "aquakin/plant/plant.py"
  - "aquakin/plant/dynamic_solve.py"
  - "aquakin/plant/steady_solve.py"
  - "aquakin/plant/recycle.py"
  - "aquakin/plant/colored.py"
  - "aquakin/plant/solve_cache.py"
  - "aquakin/plant/steady.py"
  - "aquakin/integrate/steady.py"
---

# Rules — plant solve internals (`aquakin/plant/`)

The coloured Jacobian, the parameter-slice and compiled-solve caches, and
recycle resolution (flows, concentrations, the cached maps). The plant overview
and the `Unit` contract are in `.claude/rules/plant.md`. Performance numbers are
in `docs/plant_performance.md`; accuracy measurements behind the rules below are
in `.claude/notes/plant-solve-log.md`. What each class does is in the module
docstrings of `aquakin/plant/colored.py`, `aquakin/plant/solve_cache.py` and
`aquakin/plant/recycle.py`.

## Coloured Jacobian

- **Coloured-Jacobian machinery lives in `ColoredJacobianManager`**
  (`plant._colored`), not on `Plant`. A new coloured builder must go through the
  shared probe → structural union → build → guard scaffold
  (`_build_and_guard` / `_colored_from_probe`): the guard against the dense
  Jacobian, with a fall-back to dense on a mismatch, is what keeps a coloured
  build exact.
- **The size-based decision stays on the plant's solve routing**
  (`Plant._COLORED_MIN_STATES` / `colored_jacobian_decision`); the
  manager only builds when asked. The report (`_auto_colored`), the forward
  solve and the stable-adjoint backward must all read the one gate through
  `wants_colored_jacobian`, so the reported choice is the one the solves make.
- **A state-layout change must call `plant._colored.reset()`** (a temperature
  block appended changes the state length), because the builders cache patterns
  keyed to the layout.
- **The structural pattern covers unit-state and signal couplings.** It places a
  source block for every stateful unit that emits a stream, composed with the
  state entries that unit's outlets read, which `_output_state_pattern` traces
  from its `compute_outputs` (`core/jacobian_pattern.py`). Do not declare an
  outlet pattern by hand: a declaration goes stale when `compute_outputs`
  changes, and a stale one corrupts `stable_adjoint` gradients. The trace's
  inputs, parameters, signals and time must reach it as arguments, not closed
  over: a closed-over value is a trace-time constant, and a zero start flow
  would then drop the entries it multiplies. **Signal-bus couplings are
  declared too** (`signal_coupling_pattern`): every state of a unit reading a
  signal against its producer's state, the producer's sensed units and their
  own signals; a stateless reader (a pump on a controller) passes them to every
  unit downstream. A PI output is clipped, so a probe at a saturated state
  sees no entry; never leave a coupling behind a `clip` to the probe.
  Flow-path couplings
  (TSS-dependent thickener / dewatering flows, the interface pH feedback) are
  **not** modelled structurally; they come only from the numerical probe, whose
  threshold is per row.
- **The `stable_adjoint` backward builder must fail closed.** A missed entry
  corrupts gradients there, so `pattern_coverage_misses` must find no uncovered
  entry at the default state, three perturbed copies and the concrete solve
  `y0`, or the backward falls back to dense. Do not relax this check to keep the
  coloured path on.

## Parameter-slice cache

- **`_params_for_unit` stores only concrete slices.** A concrete parameter
  vector closed over by `jax.jit` still yields traced slices; storing one on the
  plant leaks it into another trace.

## Compiled-solve caches and structure changes

- **All solver-run memoization that bakes in reactor conditions lives in
  `SolveCache`** (`plant._solve_cache`: the jitted forward and
  `solve_sensitivity` solves, the steady-state IFT sensitivity kernel, the PTC
  steady solves, the continuation and arclength kernels, the located-event
  segment solves under an `"events"` key).
  A new compiled artefact of that kind is stored there, so one `invalidate()`
  drops it.
- **A compiled-solve key includes `RecycleResolver.cache_flags()`**: the
  map-constancy verdicts select the cached-map code traced into the RHS.
- **A condition mutator calls `plant._solve_cache.invalidate()`**, never
  hand-clears named dicts: clearing some caches and not others silently reuses
  stale conditions.
- **A structure change goes through `plant._structure_changed()`**
  (`solve_cache.structure_changed`). Every mutator that adds a unit, a
  connection or an influent calls it, and so does `set_temperature_model` (it
  changes the state length and the recycle temperature map's verdict); every new structure-derived memo is
  cleared in it (not by each mutator), so an edited plant solves as if it had
  been built that way.
- **Plants built from one spec share their `"jit"` and `"steady_jit"`
  programs** through a bounded process-wide store (`SolveCache.share_as`, set
  by `plant_from_spec` to the plant class and `_built_fingerprint`: the spec
  fingerprint with the models and tables digested *as loaded*). Read and write
  those two stores with `SolveCache.get` / `put`, never the dicts, or the
  sharing is skipped. Equal identity must mean an identical program, so
  anything a from-spec plant compiles in must be in the spec fingerprint or in
  the settings key. Every change to a plant must go through `invalidate()`
  (which ends sharing and withdraws what the plant published: a published
  program closes over its plant, and a retrace reads that plant's new state);
  `invalidate(keep_shared=True)` is only for work every plant of the identity
  does identically before compiling (the time-unit resolution). Keys that name
  an object by `id` pass it to `put` as `keep_alive`. The continuation and
  arclength kernels close over the call's `rhs`, so they are not shared.
- **A unit setting or an influent edited in place is caught by
  `check_settings`** (`solve_cache.py`, called from `_build_state_layout` on
  every solve): `structure_changed` records each unit's constructor fields, and
  a difference at a solve drops the programs and ends sharing, so the edit is
  solved and never published under the spec's identity. Units stay
  mutable (the library sets their fields itself). It sees a reassigned field
  and an item set in a dict or list field, not an array or other object
  changed in place. A legitimate internal change to a constructor field after
  a structure change would end sharing: derive such state in private fields.
- **A key holds the value of every array a program closes over.** The
  continuation and arclength kernels bake in `scale_floor` and the known
  point's `scale`, so their keys carry those values (`atol_cache_key`); a key
  without them reuses another call's scale. A diffrax adjoint is keyed by its
  type and settings (`_adjoint_key` in `integrate/_cache.py`), not its `id`:
  `reactor_adjoint()` builds a new one per call, and an `id` key never hits. A
  user solver is keyed by value (`solver_cache_key`), never by class name: two
  solvers of one class with different Newton tolerances are different
  programs. The plant keys the caller's solver, before colouring replaces it.

## Arclength continuation must not jump branches

- In `arclength_continuation_solve` (`integrate/steady.py`), a converged
  corrector step farther than `max_correction * dsigma` from its predictor must
  be rejected and retried shorter. Near a fold the step's hyperplane also cuts
  the other branch; accepting that corrector hides the fold and reports the
  other branch as the operating point. Keep this check when changing the step
  control or the corrector.

## What a converged steady state is

- **`converged` needs the root check, not the residual alone.** `ptc_forward`
  reports it only when the scaled residual meets `tol` and
  `relative_newton_step` is at most `ROOT_STEP_MAX`: the residual is relative
  to `|y|`, so it alone accepts a state growing without bound and any point of
  a continuum of roots (a singular `dF/dy`). A new steady driver tests both.
  A *held* state (zero row and zero rate: a heat-balance `T` no inflow carries)
  is released by `release_held_states` in the root check and the dense IFT, so
  it does not make `J` singular; a conserved quantity (a zero column) still does.
- **The non-negativity clamp is per state.** `nonneg` is a bool or a boolean
  mask (`nonneg_mask` / `clamp_nonneg`); the plant builds it in
  `_clamped_states` from the units that are a `SignedStateUnit`. A unit with a
  state that can be negative (a controller integral) implements
  `signed_states`, or its steady root is unreachable under a trace.
- **A steady floor comes from the state's own scale** (`steady_scale_floor`, or
  the plant's per-unit `_steady_scale_floor`), never a literal: a floor of 1
  turns the test absolute for a mol/L model, which its start already meets.

## The steady state's IFT rule

- **`_ift_state`'s JVP evaluates `J` and `dF` at `_ift_state(rhs, y_star, params)`,
  never at the bare `y_star`**, which carries no tangent: otherwise a derivative
  of the derivative drops how the root moves with `params`, and second
  derivatives through a steady state come out wrong with no error.
- **A singular `J` is refused with `eqx.error_if` on `J` itself**: on the
  returned primal the check is dead code in a jitted gradient, and on the
  tangent it does not survive transposition; `J` is read by both.
- **Everything `rhs` reads that a gradient may be taken in goes in `params`**
  (a reactor's condition fields too): what `rhs` closes over gets a zero IFT
  derivative.
- **The IFT uses `jac_fn` only when it is a `StructuredJacobian`** (a traced,
  structural pattern). A plant's probed builder is guarded at the warm start
  only, so the gradient keeps the dense `jacfwd` and solve.

## Recycle resolution

- **Recycle resolution lives in `RecycleResolver`** (`plant._recycle`), with
  its tri-state map-constancy caches; keep it out of the plant's assembly code.
- **Recycles are resolved exactly and gain-independently per RHS, never by
  iterating to a tolerance inside the jitted, differentiated RHS.** Flows
  (`_resolve_flows`) and concentrations (`_resolve_recycle_concentrations`) are
  each an affine map, probed once at zero plus once per back edge and solved as
  `(I − A)x = b` / `(I − M)c = d`. This relies on the in-cycle units (mixers,
  splitters, clarifiers) being linear in concentration at fixed flows, on the
  map being species-decoupled (the ASM↔ADM translator is fed by a digester state
  and so never enters the cyclic map), and on edges of different models not
  coupling. A new unit that breaks one of these inside a recycle loop must be
  handled by the refinement below, not by more probe passes.
- **`recycle_tol` (default `1e-8`) closes the non-affine residual adaptively.**
  `_adaptive_recycle_refine` iterates the full flow-and-concentration (and
  temperature) fixed point from the affine seed with a `jax.lax.while_loop`
  (capped at `recycle_max_passes`, default 100) inside `jax.lax.custom_root`, so
  the derivative is the implicit-function-theorem tangent and AD cost does not
  grow with the iteration count. It must iterate `Q` together with `C`:
  iterating `C` alone solves the wrong problem when an in-loop flow depends on
  concentration. Do not replace it with a fixed pass count: the fixed
  `recycle_passes` mop-up (default 3, used when `recycle_tol=None`) leaves a
  residual of order `rho**passes`, and `rho` (the loop's spectral radius) is
  topology-dependent and not bounded away from 1, so a fixed count can give a
  silently wrong steady state (`.claude/notes/plant-solve-log.md`).
  `recycle_tol` is read inside `_resolve_recycle_concentrations`, so it reaches
  every solve path without threading.
- **A recycle loop with no outlet is refused before any flow is solved**
  (`_refuse_closed_loops`, a `WiringError` naming the loop's units): every exit
  returning to the loop gives the flow map `A` an eigenvalue of 1, so
  `(I − A)x = b` has no solution and the solve would only run out of steps. Each
  solve entry point (dynamic, `steady_state`, forward sensitivity) calls it first
  on concrete inputs; a new entry point must too.
- **The one-time concrete guards run before the `events=` branch** of the
  dynamic solve (`_run_one_time_guards`): the flow-affinity check,
  `_check_recycle_convergence` (warns, never blocks; skipped under tracing and
  without recycle edges) and the map-constancy checks. An events-only plant
  (SBR, control study) must still get the diagnostics and the cached maps.

### Cached recycle and flow maps

- **`M` (concentration), `MT` (temperature) and `A` (flow) are cached once per
  solve only when verified state-invariant.** `_check_recycle_map_constant` and
  `_check_flow_map_constant` compare each map at three materially different
  states (concrete only, once per plant); a map that varies is re-probed every
  RHS. `MT` is constant in heat-balance mode and when no temperature is carried,
  but not in algebraic mode, where temperature passes through reactors on the
  concentration-dependent flows. Do not cache a map without this check: there is
  no mid-solve re-guard.
- **A plant with a flow setpoint written as an expression that reads `t` caches
  none of the maps** (`RecycleResolver.has_scheduled_setpoints`, read from the units'
  `ScheduledSetpointUnit.scheduled_setpoints`, checked before any probe). One over
  named constants alone is constant in time, like a number, and keeps them. The
  guards probe states at one `t`, so they cannot see a map that moves in time,
  and such a setpoint moves both: a fraction (`f_PS`) or a threshold changes
  `A`, and any flow, absolute ones included, changes the mixing and thickening
  weights of `M` in a loop of stateless units. Decide it from what the units
  declare, never by probing more times (a `step` lands between any samples). A
  `PiecewiseConstantSchedule` on the Takács clarifier is not declared and keeps
  the cache: it is an absolute flow into a stateful unit, whose outlets reach
  neither map. **A pump on a control signal (`SetpointSplitter.flow_signals`)
  is declared too**: the signal moves with the state, and the guards' three
  states can all leave a controller saturated, so they cannot be trusted to see it.
- **A flow rule that reads the signal bus is a `SignalFlowUnit`**; the flow
  solve then computes the bus from the states (`RecycleResolver.flow_reads_signals`)
  and passes it in `FlowContext.signals`, held fixed across the probe like the
  states. A caller that already has the bus passes it (`signals=`) rather than
  computing it twice. A pumped flow does not depend on its splitter's inflow, so
  it moves only `b`, never `A`, and the flow solve stays exact.
- **The maps are built from the runtime `params`**, so the gradient flows
  through them and a parameter sweep stays correct. `_compute_flow_map` coerces
  `params` first so the flow-setpoint block is present, matching the hot path.
- **Every path builds the cached maps through `RecycleResolver.cached_rhs`**
  (the plant RHS closed over both maps) **or `RecycleResolver.cached_maps`**
  (the maps alone, for a path that calls `_resolve_streams` directly). Do not
  call `_maybe_recycle_map` / `_maybe_flow_map` and close over `_rhs` by hand:
  the cached maps are the exactness-critical surface, so one helper wires them.
  A new solve or reconstruction path uses one of these two; a compiled solve
  that takes the maps as a runtime argument (the event segments) closes over
  them with `RecycleResolver.rhs_with_maps`, the closure `cached_rhs` returns.
- **Pass `stop_gradient=True` only where the maps are closed over inside a
  custom VJP that accounts for their parameter dependence itself** — the
  discrete-adjoint primal in `Plant._esdirk_stable_adjoint` (the internal
  `"stable_adjoint"` route, reached through
  `diff=DifferentiationConfig(mode="reverse", method="stable")` on a
  differentiated solve). Everywhere else the gradient must flow through them.
- **The discrete adjoint splits its RHS.** `esdirk_adjoint_solve` takes the
  cached-map `primal_rhs=` for the forward solve and the backward `∂f/∂y` stage
  Jacobians, and keeps the map-recomputing `rhs` for the `∂f/∂θ` vjp. The vjp
  supplies the whole parameter gradient, so this split is what captures
  `∂M/∂θ` and `∂A/∂θ` for a flow-setpoint parameter (RAS, `Qw`, `f_PS`); a
  cached map closed over as a constant in the vjp would silently drop that term.
  The cached primal is used only when `M` is cached (`_recycle_map_constant`
  True); a constant `A` alone does not switch it on.
- **The cached and probed paths must give a bit-identical RHS and Jacobian**
  (the cached map *is* the probed map, and `dM/dy = dA/dy = 0`), hence
  bit-identical steady states. A long dynamic run may drift by floating-point
  operation order within the solver tolerance; that is expected, not a bug.
