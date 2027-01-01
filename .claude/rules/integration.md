---
paths:
  - "aquakin/integrate/**"
---

# Rules — `aquakin/integrate/`

ODE integration strategy: solver choice, differentiating stiff models
(`dtmax`, forward/reverse adjoints, the discrete adjoint), operator splitting,
located events, and compiled-solve caching. Loaded automatically when editing
files under `aquakin/integrate/`.

**Topic rules split out of this file** (each auto-loads for its own files; read
it on demand when a change elsewhere touches the topic):

| Rule | Loads for | Covers |
|---|---|---|
| `integration-calibrate.md` | `calibrate.py`, the `calibration/` subpackage, `seam.py`, `_linalg.py`, `fit.py`, `fisher.py`, `profile.py`, `identifiability.py`, the experiment-design modules, and the plant calibration / identifiability modules that reuse them | `calibrate()`'s internal structure and the helpers `Plant.calibrate` shares |
| `integration-differentiation.md` | `_common.py` / `_config.py` / `_solver.py`, `discrete_adjoint.py`, `forward_sensitivity.py`, `forward_solve.py`, `_simultaneous_corrector.py`, `sensitivity.py`, `colored_jacobian.py`, and `plant/sensitivity.py` / `plant/dynamic_solve.py` / `plant/colored.py` | differentiating stiff models: `dtmax`, the adjoints, the discrete adjoint, forward sensitivities |

## Layering

`integrate` must not import `plant` or `study`, not even inside a function body (`tests/unit/test_layering.py`
checks every import). Solvers generic in the right-hand side that the plant also uses live here: the PTC
steady-state kernel and the continuation drivers are in `integrate/steady.py`, which `plant/steady.py` re-exports.
Within `integrate`, the shared internals `_config.py`, `_solution.py`, `_cache.py` and `_solver.py` import no
other `integrate` module, and `_common.py` only re-exports them (its `__all__` is pinned by
`tests/unit/test_common_exports.py`; do not grow it, and put new shared code in the module for its concern). The
private names the plant layer reuses are listed in `integrate/seam.py`, the only route `plant` and `study` may
take to them (`tests/unit/test_integrate_seam.py`), so renaming one means updating the seam and its plant caller
in the same change.

**A reactor's `solve_sensitivity` supplies only its flat right-hand side, state, span and solution wrapping.** The
argument resolution (`sensitivity_request`), the error-control vector, the compile-cache key and the solve itself
are `ForwardSensitivityMixin._forward_sensitivity_solve` in `forward_sensitivity.py`, which `BatchReactor`,
`PlugFlowReactor`, `BiofilmReactor` and the axial-flow reactors inherit; a new reactor with a sensitivity solve
inherits it too rather than building its own key, so the reactors cannot drift apart. What a reactor compiles into
its right-hand side beyond the runtime `cond` (the axial reactors' inlet expressions) goes in as `rhs_key`, never
left out of the key.

**A reactor that carries `conditions` inherits `ScaleCheckedConditions`** (`integrate/_config.py`) and reads a
call's `conditions=` override through `_active_conditions`, so construction, assignment and an override all pass
`refuse_conditions_on_other_scale` (a wrong-scale temperature gives finite, wrong numbers); a reactor taking
conditions another way (a track, a CFD step) calls it where it receives them.

## A reactor's parameter names

A tool that reads a reactor's parameters by name (`calibrate`, `fit`,
`sensitivity`, `fisher_information`, `profile_likelihood`, the design and
sampling checks) gets them from `parameter_model(reactor)`
(`integrate/reactor_parameters.py`), never from `reactor.model`: a reactor with
a parameter of its own (the `DispersedFlowReactor`'s `dispersion_number`)
names a longer vector there, which its `solve` takes as `params=`. Such a
reactor caches its `ReactorParameters` view at construction, because the
sampling and discrimination checks compare it by identity with the fit's
`problem.model`. A tool that drives a reactor through `solve(C0, params=...)`
needs the reactor to carry its own inputs (the axial reactors' `inlet=`).

## ODE Integration Strategy

### Solver

Default stiff solver: diffrax's `Kvaerno3` (`order=5` selects `Kvaerno5`), differentiated by
`diffrax.RecursiveCheckpointAdjoint`. **A route that returns saved states hands them to
`negative_check.py`** (reactor or plant), which warns when one ends far below zero (#2265).

**The stage root finder is `StageChord` (`integrate/_solver.py`), which accepts a stage on its
remaining error `d·r/|1−r| < κ`** (`VeryChord` reads round-off near rest as divergence, #1687).
Never accept on a small `d` alone. The lean loop has its own test, which accepts a small first
correction. **Both refuse a stage whose equation is unsolved** (#2148): a residual entry moving its
state over a tolerance in the step, that one correction did not halve (rounding excepted:
`ROUNDING`). The test reads diffrax's stage arguments, so a solver that runs its own stages passes
them too. A subclass forms its Jacobian in `linearized`, not `init` (skipped at a zero implicit
weight). `persistent_newton=True` makes the chord iterate while it contracts; `reuse_jacobian=True`
(`reused_jacobian.py`) also keeps one Jacobian over steps. Keep both opt-in: they move golden
numbers. They travel as the solver `configured_solver(integrator)` gives, on every path that
honours `IntegratorConfig.solver`; do not thread a flag. Keep the matrix out of a `lax.cond` around
the stages: it cost 25 % on BSM2. The lean loop, the plant's sensitivity correctors and the PTC
steady solve take neither, a reactor's `solve_sensitivity` only `persistent_newton`.

**A step whose stage solve failed has a zero derivative.** Differentiating
through `diffeqsolve` differentiates every attempted step, and a failed root
find can stop at a NaN iterate (a negative state under a `sqrt`, in a model
without `clip_negative_states`): its arithmetic gives NaN even against a zero
cotangent, and optimistix's implicit JVP raises on the NaN linear solve.
`_run_diffeqsolve` therefore wraps the solver in
`differentiable_through_rejections` (`_solver.py`), whose step gives a failed
step a zero tangent and never forms its derivative. That is exact only because
such a step is always rejected (diffrax reports an infinite error for it and
`build_step_controller` sets no `dtmin`): do not give the controller a `dtmin`
without revisiting it. Keep its `lax.cond` predicate unbatched
(`eqxi.unvmap_any`): under `vmap` a batched predicate turns the cond into a
`select` that batches diffrax's stage counter, which refuses it. The forward
pass is unchanged, bit for bit.

**Adjoint choice and forward-mode AD.** A reactor takes one `settings=SolverSettings(...)`
(not loose `rtol=`/`atol=`/`integrator=`/`diff=`, nor `adjoint=`); its diffrax adjoint
comes from `settings.diff` (`reactor_adjoint`). The default `RecursiveCheckpointAdjoint` is
**reverse-mode only** (it registers a `custom_vjp`, so `jax.jvp`/`jacfwd` are
rejected); `mode="forward", method="through_solve"` gives the reactor
`DirectAdjoint` (`aquakin.forward_adjoint()`), differentiable in both modes at
the cost of memory. `calibrate` and `sensitivity` build the forward adjoint
internally from `diff.mode`; `dgsm` cannot (its `fn` builds the reactor).
**Advice to users names the real keyword arguments.** Every error message or
docstring that tells a user how to switch AD direction or adjoint uses the
constants in `integrate/_config.py` (`FORWARD_DIFF`, `FORWARD_THROUGH_SOLVE_DIFF`,
`STABLE_REVERSE_DIFF`, `FORWARD_REACTOR_REMEDY`, `DTMAX_REACTOR_SETTINGS`); do
not write the spelling out again, and do not name removed keywords (`ad_mode=`,
`gradient=`, a reactor `adjoint=` / `diff=`), which once survived every remedy.
`tests/unit/test_user_hints.py` fails on a message or public docstring that names
a keyword the API does not take. A hand-taken reverse gradient through `reactor.solve` is
guarded by `reactor.check_gradient_finite(g)` or `aquakin.check_finite_gradient`. `Plant.solve` with the default `diff`
(reverse, `method="stable"`) routes a differentiated stiff plant to the cap-free
discrete adjoint and keeps a plain forward solve on the fast cached path, so a
plant gradient is finite by default with no `dtmax` to tune.
`dgsm(..., diff=DifferentiationConfig(mode="forward"))` is the forward-mode
screen (`integration-differentiation.md`). The **full** second-order
AD Hessian (`jax.hessian`) is best avoided: with the default adjoint it hits
the `custom_vjp` wall, and even with `DirectAdjoint` the second derivatives
through the stiff solve disagree with finite differences. Use a first-order Gauss–Newton
`H = JᵀJ` instead (see `calibrate(laplace=LaplaceConfig(method="gauss_newton"))`).

**The default `atol` is `rtol` times each component's magnitude** (`resolve_state_atol`, `resolve_layered_atol`,
the plant's `_solve_start`); a reactor's is the live `SolverAttributes.atol`, re-resolved when `rtol` changes, and lowered
for a small start by `state_scaled_atol` inside the compiled solve or its key, never under a key holding the unscaled
floor. Read a reactor's config through the live `SolverAttributes.integrator`, never a copy, so `solve` and `solve_sensitivity` agree.

**A failed solve is checked on the host.** `_run_diffeqsolve`, the forward
sensitivity and the lean `forward_solve` loop return a failed solve with its
diffrax `result`, so every caller must pass it to `check_solve_result` in
`integrate/_solver.py`: raising inside the program makes JAX log Equinox's
banner first. Under a trace it restores the runtime check (gradients still fail).
**A collapsed step size is found after the failure, never by a `dtmin`.** A
diffrax solve runs `recording_step_controller` (or wraps its controller in a
`StepRecorder`), saves through `with_controller_state`, and hands
`solve_status(sol)` to `check_solve_result`, which raises `StepCollapseError`
(a `StepBudgetError`) when the budget ran out with the last proposed step
within `COLLAPSED_STEP_SPACINGS` spacings of `t`. A solve returning bare
`sol.result` loses that diagnosis. The recorder takes exactly the bare
controller's steps; keep it so, and keep `build_step_controller` returning the
bare `PIDController`, which the stable-adjoint tests inspect. The lean
`forward_solve` loop carries the same `LastStep` (shared `recorded_step`) and
returns a `SolveStatus` with `stops_on_collapse`: it stops below the spacing of `t`, and that after
a finite state is also a `StepCollapseError`, through the same check and message; a reactor running a model's rates passes it a `diagnose` (`integrate/collapse.py`).

**An implicit solve's linear solver is `ExactZeros(...)`** (`integrate/exact_zeros.py`): a bare pivoted LU leaves round-off for an absent organism, which then grows (#2070). **A backward one is `solve_transposed`**: the organism's cotangent is huge, and pivoting leaves its round-off in the others' (#2159). **A step's forward derivative puts the zero back** (`absent_tangents.py`: an exact test of the stage equations, no tolerance, made again at each order, since a zero of a derivative need not be one of the next; ESDIRK only). **An input interpolated between samples is a `SampledCallable`** (`interpolated_conditions`, the plant's
`sampled_rhs`: influent records and `SampledInputUnit`s), and so is a right-hand side fed by an expression of time with `step()` switches (the plant's `sampled_rhs`, the axial reactors' `_Inlet.landing_on_switches`, both from `TimeExpression.switch_times`): every driver ends a step on each of `sample_times(rhs)`, or a quiet solve steps over a
short feature with a zero error estimate. `with_jumps` marks a function with jumps found elsewhere (an SBR's phases). A solver above its cubic-Hermite dense output (`order=5`) also
lands on its save times (`landing_save_times`), or a saved value misses `rtol` by 10-500x.

**A running integral of the state is a quadrature (`integrate/quadrature.py`, `_run_diffeqsolve`'s rhs), never an
ODE state.** Keep its rows out of the Newton system, the error norm (`StateBlockNorm`) and a joint interpolation
(`BlockInterpolation`): each changes the state's steps or saves, which stay bit-identical (`tests/integration/test_quadrature.py`).

**Two solves call `diffrax.diffeqsolve` themselves, not `_run_diffeqsolve`:** the reactor forward
sensitivity (its controller bounds `[y; S]`, its linear solver is the `SimultaneousCorrector`) and
the discrete adjoint's forward pass (a `ClipStepSizeController` on the observation times,
`SaveAt(steps=True)` with the stages, no diffrax adjoint). Both build their solver and controller with
`build_implicit_solver` / `build_step_controller`; a new solve uses `_run_diffeqsolve` unless it
needs something it does not take, and then builds from those two the same way.

### Operator Splitting

Transport and reaction are decoupled at all scales:

| Scale | Transport | Reaction |
|---|---|---|
| 0D batch | n/a | Diffrax directly |
| 1D PFR | advection/diffusion step | Diffrax reaction sub-step |
| 3D CFD | OpenFOAM transport step | Diffrax (or C++ stiff solver) reaction sub-step |

The ODE integrator only ever sees the reaction sub-problem — a pure chemistry
integration over one transport timestep at a fixed spatial location.

### Located events (`integrate/events.py`)

`aquakin.Event` + `solve_with_events` locate a discontinuity (a pump switch, an
SBR phase, a level limit) exactly and apply a reset there. `BatchReactor.solve`
and `Plant.solve` take `events=`; the solution carries `events_log` of `(time, name)`.

- **The event path reuses the plain solve's two pieces**: the RHS
  (`make_chemistry_rhs` for a reactor, `self._rhs` for the plant) and
  `_run_diffeqsolve` per segment, through one driver (`_drive`). Do not give it its
  own RHS or integrator: an identity reset must reproduce `solve()` (`test_events.py`).
- **An `Event` has exactly one trigger**: `at_times=` (time event) or `cond_fn` (state
  event, root-found, filtered by `direction`), plus optional `apply` and `terminal`.
- **A reported point at a firing is pre-reset**, for `t_eval` points and for the
  single final point with `t_eval=None` alike, so the two agree; a time event at
  exactly `t0` is applied to `y0` and logged.
- **With `time_unit=`, events are in the requested unit**:
  `events_to_native_time` converts copies and scales the log back. The plant
  converts only the user's events; the SBR cycle events are native.
- **Time events only: the solve is differentiable and traces under `jax.jit`.**
  Segment boundaries are static and `t_eval` points are assigned by mask, so do
  not add a concrete conversion (`np.asarray`, `float()`, a Python `if`) of
  `t_eval`, `y` or `args` on that path. A stiff reverse gradient still needs the
  `dtmax` cap.
- **Any state event: the loop is an eager forward simulation**, not
  differentiable through the switch (use a smoothed `cond_fn` for that);
  `max_segments` refuses a reset that re-fires without advancing.
- **One crossing, one firing**: a segment restarts a round-off either side of the
  root, so a fired event its reset did not move is judged from just past it
  (`_Thresholds`, a runtime shift; `_crossed` too), for `direction=0` as well.
- **The plant's `events=` cannot be differentiated through the stable discrete
  adjoint** (it has no segmented form) and refuses `colored_jacobian=True`
  (no coloured Jacobian); it takes `integrator.solver` and `persistent_newton`
  through `configured_solver`. The low-level `Plant.solve(event=<diffrax.Event>)`
  (one terminating event, used by `run_to_steady_state`) is a different thing.

### Compiled-solve caching

Compiling a stiff solve dominates its cost, so repeated solving must not
recompile (timings: `docs/plant_performance.md`; the plant's caches:
`plant-solve.md`).

- **`load_model` is cached by name** and returns the same object
  (`clear_model_cache()` resets it); the solver caches key on that identity, so
  a `CompiledModel` must not be mutated after its first solve.
- **Reactor solves share a module-level cache** (`integrate/_cache.py`) keyed by model identity, solver settings
  and call signature, across instances; `BiofilmReactor` keeps its own. **An attribute a program is compiled from is
  in every key (the sensitivity's `rhs_key` too), or in the class's `_fixed` (`FixedWhenBuilt`)**, else an edit gives a
  stale or another reactor's answer (#2052). What is compiled on first use and kept is built outside a caller's trace.
- **A kept program closes over values or `settings_snapshot(self)`, never `self`** (#2170): JAX traces it again once its
  traces are released (aquakin does that itself), and it would read what was assigned to the reactor since.
- **Times are runtime arguments, never baked into a compiled solve or its
  key**: the batch, biofilm and plant `t0` / `t1` (the plant's diffrax,
  `forward_fast` and sensitivity solves), the particle track's sample times
  and fields, a segment's bounds, `y0`, `args`. So a solve to a new end time (a
  Fisher information to a new last sample, a sweep over durations), a plant
  run window by window, or an ensemble of same-shape tracks compiles once.
  The batch and biofilm reactors and the plant's diffrax forward solve
  jit their solve through `jitted_span_solve` (`_solver.py`), which takes the
  span and an optional `t_eval` at call time; a reactor with the same shape of
  solve uses it rather than writing one jitted body per `SaveAt`.
- **Located-event segments share one compiled program per solve**
  (`events.build_segment_solver`), keyed by `SegmentSettings.cache_key()` (no `atol`: a runtime
  argument, kept out of the closure), whether a grid is reported, and `events.segment_signature` (the state events'
  `cond_fn` / `direction`). A `cond_fn` keys by its own equality, so wrap it in a
  value object (as `_InRequestedTime`), never a fresh lambda; it must be pure in
  `(t, y, args)` (owner's decision: documented, not keyed on its globals).
- **A key never omits anything that changes the compiled result.** Under
  tracing the key (which materializes `atol`) is `None` and the cache is
  bypassed: the solve is traced into the outer computation. `_coerce_atol`
  returns a traced `atol` unchanged, so do not add a `float()` there.
- **Do not cache the plant's stable-adjoint route**: its `custom_vjp` is traced into the outer reverse
  pass, which an inner `jax.jit` does not compose with, and no public call reaches it with concrete
  inputs. `run_to_steady_state` is run-once and uncached.
- **These caches remove duplicate compiles within a process only.** Across processes, JAX's persistent
  compilation cache serves Diffrax solves too once every program is admitted (minimum compile time 0),
  which the fast CI jobs use (`docs/ci.md`); aquakin does not turn it on for users.
