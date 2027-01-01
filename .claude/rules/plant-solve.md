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

The coloured Jacobian, the solve caches, recycle resolution and the PTC steady
solve. The plant overview and the `Unit` contract: `.claude/rules/plant.md`;
performance: `docs/plant_performance.md`; accuracy measurements:
`.claude/notes/plant-solve-log.md`; what each class does: the module docstrings.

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
- **Every edit resets the coloured-Jacobian builders**, through `solve_cache.plant_edited`
  (structure changes and in-place edits alike): the builders cache patterns and seed matrices
  built for the right-hand side and state length before the edit, so a model swapped in place
  or an IFAS `n_layers` edit would otherwise give wrong gradients or mismatched shapes.
- **The structural pattern covers unit-state and signal couplings.** It places a
  source block for every stateful unit that emits a stream, composed with the
  state entries that unit's outlets read, which `_output_state_pattern` traces
  from its `compute_outputs` (`core/jacobian_pattern.py`). Do not declare an
  outlet pattern by hand: a declaration goes stale when `compute_outputs`
  changes, and a stale one corrupts `stable_adjoint` gradients. The trace's
  inputs, parameters, signals and time must reach it as arguments, not closed
  over: a closed-over value is a trace-time constant, and a zero start flow
  would then drop the entries it multiplies. **Signal-bus couplings are
  declared too** (`signal_coupling_pattern`): each state of a unit reading a signal against its
  producer's state, the producer's sensed units and their own signals; a stateless reader (a pump
  on a controller) passes them downstream. A PI output is clipped, so a probe at a saturated
  state sees no entry; never leave a coupling behind a `clip` to the probe.
- **Couplings between units come from the wiring, never from a probe alone** (`wiring_pattern.py`:
  one stream sweep traced with every value unknown, its recycles followed round). A flow that is
  zero at the probed state hides all it carries, and the backward pass then returned 0 or NaN
  (#2050). `test_self_coupling.py` has every way a unit can read itself: extend it with a new one.
- **The `stable_adjoint` backward builder must fail closed.** A missed entry
  corrupts gradients there, so `pattern_coverage_misses` must find no uncovered entry at the
  default state, perturbed copies (later times too) and the solve's `y0`, or it falls back to
  dense. Do not relax this. Its time column is declared full, never probed: a probe near `t0`
  misses an input that changes later (#2097).
- **Each coloured backward step is checked too** (`integrate/pattern_miss.py`, #2108) by an exact
  `J^T kappa` from the parameters' own vjp; a miss is redone dense and warned of. `ROUND_OFF` keeps
  the noise of cancelling terms from passing for one. No `while_loop`: it stops `grad(grad)`.

## Parameter-slice cache

- **`_params_for_unit` stores only concrete slices.** A concrete vector closed over by
  `jax.jit` still yields traced ones; storing one on the plant leaks it into another trace.

## Compiled-solve caches and structure changes

- **A check or probe that reads values runs where `is_concrete(plant, params, y0)` (`plant/concrete.py`), under
  `outside_trace()` (`core/tracing.py`; not `jax.ensure_compile_time_eval`, which fires a unit's `error_if`), its time and other inputs made there too**: inside a caller's `jax.jit` JAX
  traces an operation on constants as well (`tests/integration/test_recycle_plant_inside_jit.py`).
- **All solver-run memoization that bakes in reactor conditions lives in `SolveCache`**
  (`plant._solve_cache`: the jitted forward and `solve_sensitivity` solves, the steady-state IFT
  sensitivity kernel, the PTC steady solves, the continuation and arclength kernels, the
  located-event segment solves under an `"events"` key). A new compiled artefact of that kind is
  stored there, so one `invalidate()` drops it.
- **A program that traces the cached maps (`RecycleResolver.cached_rhs` / `cached_maps` / `rhs_with_maps`)
  keys on `RecycleResolver.cache_flags()`**, whose verdicts select that code; the dense PTC forward (`_cached_steady_forward`) probes each RHS, so its key omits them.
- **A condition mutator calls `solve_cache.plant_edited(plant)`** (the compiled programs, the
  coloured builders and the recycle maps' constancy verdicts), never `invalidate()` alone or
  hand-cleared dicts: clearing some caches and not others silently reuses stale conditions.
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
  those two stores with `SolveCache.built` (it builds outside the caller's trace, #1981), never the dicts, or the
  sharing is skipped. Equal identity must mean an identical program, so
  anything a from-spec plant compiles in must be in the spec fingerprint or in
  the settings key. Every change to a plant must go through `invalidate()`
  (which ends sharing and withdraws what the plant published: a published
  program closes over its plant, and a retrace reads that plant's new state);
  `invalidate(keep_shared=True)` is only for work every plant of the identity
  does identically before compiling (the time-unit resolution). Keys that name
  an object by `id` pass it to `put` as `keep_alive`. The continuation and
  arclength kernels close over the call's `rhs`, so they are not shared.
- **A key holds the value of every array a program closes over.** The
  continuation and arclength kernels bake in `scale_floor` and the known
  point's `scale`, so their keys carry those values (`atol_cache_key`); a key
  without them reuses another call's scale. A diffrax adjoint is keyed by its
  type and settings (`_adjoint_key` in `integrate/_cache.py`), not its `id`:
  `reactor_adjoint()` builds a new one per call, and an `id` key never hits. A
  user solver is keyed by value (`solver_cache_key`), never by class name: two
  solvers of one class with different Newton tolerances are different
  programs. The plant keys the caller's solver, before colouring replaces it.

- **Dropping a program does not free it**: JAX's tracing caches keep it, and its
  plant (#2263). `integrate/trace_release.py` clears them now and then, counting
  `SolveCache.get` misses, `_discrete_adjoint_solve` and `solve_steady_state`; a new route that
  builds programs outside both calls `program_added()`. Tests turn it off.

## What a converged steady state is

- **A returned steady state is checked in one place**, `state_checks.check_returned_state`,
  which both plant steady solvers call once; a check of a solve's *input* goes in `check_solve_start`.
- **Arclength must not jump branches**: `arclength_continuation_solve` rejects (and retries shorter) a corrector step
  farther than `max_correction * dsigma` from its predictor; near a fold it lands on the other branch, hiding the fold.
- **Every route's answer goes through `keep_traces`** (#2279), judged against its start or last accepted point, not a prediction.
- **A result's `check` uses none of its search's tests, floors or verdicts** (`integrate/steady_check.py`): it decides again
  from the rates and the Jacobian. A growth counts only if every state close by shows it (a Takács flux switches at the root), and
  what washes out is measured against what the start held. One event, one message: a failed check gives no `WashedOutWarning`.
- **The search needs `relative_newton_step <= ROOT_STEP_MAX` besides the residual**, which alone accepts an unbounded
  state or a continuum of roots; `release_held_states` first frees a held state (zero row and zero rate).
- **It also needs a stable root** (`root_growth_rate <= tol`), taken on `J` before `release_held_states`: PTC can land
  on washout inside the basin. It drops only a state absent at the start **and** the root (`start=y0`). Never apply it to a forward run: a non-smooth unit (Takács `takacs` flux) shows growth at a root it reaches.
- **PTC follows the plant's path** (#2198): one time step for all states, its length from
  its error (`_euler_step`). Never scale the step by a state's size: that path can end in
  another stable steady state. Keep `_PTC_GROWTH_GUARD`, or a long step reverses a growth.
- **Clamp per state**: `nonneg` takes a mask (`nonneg_mask`); a unit declares a signed state `signed=True` in its layout, read by `_clamped_states`.
- **A default time limit is a `clock_defaults.Days`, a default tolerance on a rate a `day_tolerance.PerDay`** (a literal is 86 400 times looser on seconds); a caller's is on the plant's clock.
- **A floor comes from the state's own scale** (`steady_scale_floor`, the kernels'
  default), never a literal 1, which makes the test absolute for mol/L.

## The steady state's IFT rule

- **`_ift_state`'s JVP evaluates `J` and `dF` at `_ift_state(rhs, y_star, params)`, never at the bare `y_star`**,
  which carries no tangent: otherwise a derivative of the derivative drops how the root moves with `params`, and
  second derivatives through a steady state come out wrong with no error.
- **`steady_state_sensitivity` has its own IFT kernel**, which must release held states too (#2074); it warns that
  their own derivative is given as 0, and `return_jacobian` keeps `dF/dy` as it is.
- **Refuse a singular `J` with `eqx.error_if` on `J`**, which the tangent and its transpose both read. **Pass what a
  gradient may reach in `params`** (condition fields too): what `rhs` closes over gets a zero derivative.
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
- **`recycle_tol` (default `1e-8`) closes the non-affine residual adaptively.** `_adaptive_recycle_refine`
  iterates the flow-and-concentration (and temperature) fixed point from the affine seed in a
  `jax.lax.while_loop` (capped at `recycle_max_passes`, default 100) inside `jax.lax.custom_root`, so the
  derivative is the implicit-function-theorem tangent and AD cost does not grow with the passes. It must
  iterate `Q` with `C`: `C` alone solves the wrong problem when an in-loop flow depends on concentration.
  Do not replace it with a fixed pass count: the `recycle_passes` mop-up (default 3, used when
  `recycle_tol=None`) leaves a residual of order `rho**passes`, and `rho` (the loop's spectral radius) is
  not bounded away from 1 (`.claude/notes/plant-solve-log.md`). `recycle_tol` is read inside
  `_resolve_recycle_concentrations`, so it reaches every solve path. A refine that stops at the cap leaves
  the loop's flows inconsistent: `_check_recycle_refine` (the one-time check when `recycle_tol` is set)
  warns with the `recycle_max_passes` that closes the loop, never advice about a setting that does not apply.
- **A recycle loop with no outlet is refused before any flow is solved**
  (`_refuse_closed_loops`, a `WiringError` naming the loop's units): every exit
  returning to the loop gives the flow map `A` an eigenvalue of 1, so
  `(I − A)x = b` has no solution and the solve would only run out of steps. Each
  solve entry point (dynamic, `steady_state`, forward sensitivity) calls it first
  on concrete inputs; a new entry point must too. Likewise `dynamic_solve.check_start_finite` (a NaN / infinite `y0`,
  `params`); one that traces its solve (reverse `dynamic_sensitivity`, `calibrate`) calls it first: `solve` skips a tracer.
- **A limit of an outlet to the inflow takes `slack=FLOW_ROUND_OFF * Q_in`** (`at_least`, `within`; #2149): an unfed loop sits on it, and round-off past it makes the loop's equation singular.
- **The one-time concrete guards run before the `events=` branch** of the
  dynamic solve (`_run_one_time_guards`): the flow-affinity check,
  `_check_recycle_convergence` (warns, never blocks; skipped under tracing and
  without recycle edges) and the map-constancy checks. An events-only plant
  (SBR, control study) must still get the diagnostics and the cached maps.

### Cached recycle and flow maps

- **`M` (concentration), `MT` (temperature) and `A` (flow) are cached once per solve only when verified
  state-invariant.** `_check_recycle_map_constant` and `_check_flow_map_constant` compare each map at three
  states (concrete only, once per plant); one that varies is re-probed every RHS. `MT` is constant in heat-balance
  mode or with no temperature carried, not in algebraic mode. Do not cache a map unchecked: nothing re-checks mid-solve.
- **With `recycle_tol=None` nothing corrects a stale map, so none is kept on probes** (#2104): `M` / `MT` only if
  `_passes_through` proves them zero, `A` only if every unit between the recycle edges declares
  `constant_flow_gain` (`ConstantFlowGainUnit`), beside its own `flow_outputs`; never on a gain that switches.
- **A plant with a flow setpoint written as an expression that reads `t` caches
  none of the maps** (`RecycleResolver.has_scheduled_setpoints`, read from the units'
  `ScheduledSetpointUnit.scheduled_setpoints`, checked before any probe). One over
  named constants alone keeps them. The guards probe states at one `t`, and such a
  setpoint moves both maps: a fraction (`f_PS`) or a threshold changes `A`, and any
  flow the mixing and thickening weights of `M` in a loop of stateless units. Decide it from what the units
  declare, never by probing more times (a `step` lands between any samples). A
  `PiecewiseConstantSchedule` on the Takács clarifier is not declared and keeps
  the cache: it is an absolute flow into a stateful unit, whose outlets reach
  neither map. **A pump or a dose on a control signal (`SetpointSplitter`, `DosingUnit`)
  is declared too**: the signal moves with the state, and the guards' three
  states can all leave a controller saturated, so they cannot be trusted to see it.
- **Under an influent whose flow varies (`flow_varies()`), `M` and `MT` are cached only if zero for every flow**
  (`RecycleResolver._passes_through`): the flow sets the mixing weights of a loop of stateless units. The zero is proved
  from the sweep's structure (`jacobian_pattern`), not probed; a loop through a tank (every BSM recycle) keeps `M`.
- **A flow rule that reads the signal bus is a `SignalFlowUnit`**; the flow
  solve then computes the bus from the states (`RecycleResolver.flow_reads_signals`)
  and passes it in `FlowContext.signals`, held fixed across the probe like the
  states. A caller that already has the bus passes it (`signals=`) rather than
  computing it twice. Give the solve the flow the outlet carries, never a nominal one (the
  refinement's cap can leave a rest). A pumped flow moves only `b`, never `A`, so it stays exact.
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
