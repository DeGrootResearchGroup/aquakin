"""Cap-free reverse-mode gradients of stiff solves via a hand-written discrete adjoint.

Reverse-mode autodiff *through* a stiff implicit solve (diffrax's
``RecursiveCheckpointAdjoint``) returns non-finite values above an integrator
step-size threshold. The cause is not ill-conditioning -- the per-step operator
``I - dt*J`` stays well-conditioned -- but a floating-point **range overflow in
the reverse accumulation**: the solver stores the stage vector-field values
``f_i ~ ||J||*y`` (large for stiff modes), and reverse-mode AD forms cotangents
of those large stored values, scaled by ``dt`` and compounded across stages and
steps, which exceed the float64 range even though the true gradient is finite.
The usual workaround is a global ``dtmax`` cap that forces tiny steps over the
whole solve.

This module removes the cap by **not differentiating through the solve at all**.
The forward pass is an ordinary (robust, adaptive) diffrax solve; the backward
pass is the *discrete adjoint* written out by hand as a per-step recurrence over
the saved trajectory. For each step the adjoint is a single transposed linear
solve through the same well-conditioned operator the forward step used -- a
contraction, so the cotangent stays bounded and nothing overflows. This is the
classical discrete-adjoint construction for implicit Runge--Kutta methods
(Sandu 2006, *On the Properties of Runge--Kutta Discrete Adjoints*; the forward/
adjoint/tangent integration of FATODE, Zhang & Sandu 2014); it produces the
*exact* gradient of the discrete solve, verified against both finite differences
and the (correct but capped) ``RecursiveCheckpointAdjoint`` gradient.

Two methods are provided. :func:`implicit_euler_adjoint_solve` uses **implicit
Euler** (one implicit stage), for which the discrete adjoint needs only the
saved post-step states; its step map ``y_{n+1} = y_n + dt*f(y_{n+1}, theta)`` has
exact sensitivities

    d y_{n+1} / d y_n    = (I - dt*J)^{-1}
    d y_{n+1} / d theta  = dt*(I - dt*J)^{-1} * df/dtheta,     J = df/dy|_{y_{n+1}}

so the reverse recurrence, given the cotangent ``lam`` of ``y_{n+1}``, is
``mu = (I - dt*J^T)^{-1} lam``; ``theta_bar += dt (df/dtheta)^T mu``; ``lam <-
mu``. Implicit Euler is first order (accurate but many small steps).

:func:`esdirk_adjoint_solve` uses a **high-order ESDIRK** forward (``Kvaerno5``
when called directly with its defaults; ``order=`` or ``solver=`` choose another,
and :func:`~aquakin.calibrate` passes the reactor's own integrator order, so its
stable path uses ``Kvaerno3`` by default). The forward saves each step's stage
derivatives (diffrax dense output), so the discrete adjoint reconstructs the
stage values exactly in the backward pass -- no Newton recompute -- and applies
the transposed-stage recurrence (see that function). Either way every per-step
solve is the same well-conditioned
``I - gamma*dt*J`` (a contraction), so the cotangents stay bounded with no cap.
Its ``low_memory=True`` option trades that saved stage buffer (``~s``x the
trajectory) for a replay of each forward step in the backward pass, for when the
buffer is the binding memory constraint on a long, large-state solve.

**Loss at observation times.** With ``t_eval`` the solve returns the states at
those times, with the discrete adjoint injecting each observation's cotangent at
its step. To keep this exact -- without differentiating through dense
interpolation -- the forward is forced to land steps exactly on ``t_eval`` (via
``diffrax.ClipStepSizeController(step_ts=t_eval)``), so every observation time is
a step boundary. This is what lets the adjoint serve a trajectory loss (the
calibration case), not just a final-state loss.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import diffrax
import jax
import jax.numpy as jnp
import numpy as np

from aquakin.integrate import pattern_miss
from aquakin.integrate._common import (
    build_implicit_solver,
    build_step_controller,
    validate_t_eval,
)
from aquakin.integrate._config import LOW_MEMORY_NOT_REUSE
from aquakin.integrate._solver import (
    StepRecorder,
    check_solve_result,
    landing_controller,
    merged_step_times,
    sample_times,
    solve_status,
    with_controller_state,
    with_switches_passed,
)
from aquakin.integrate.exact_zeros import solve_transposed
from aquakin.integrate.reused_jacobian import ReusedJacobianKvaerno3
from aquakin.integrate.trace_release import program_added

# Shared forward-solve defaults for both discrete-adjoint solvers.
_DEFAULT_RTOL = 1e-6  # PID controller relative tolerance
_DEFAULT_ATOL = 1e-9  # PID controller absolute tolerance
_DEFAULT_DT0 = 1e-6  # initial step (the adaptive controller grows it)
_DEFAULT_MAX_STEPS = 200_000  # saved-trajectory buffer the backward scan walks
# The solve the step-budget error names. Its budget is the smaller of the
# integrator's max_steps and DifferentiationConfig.adjoint_max_steps
# (stable_adjoint_step_budget), so the label says so.
_WHAT = (
    "stable discrete-adjoint solve (its budget is the smaller of "
    "IntegratorConfig.max_steps and DifferentiationConfig.adjoint_max_steps)"
)


# The decoupled-Newton root finder, the colored-Jacobian root finder, and the PID
# controller are all built by the SHARED helpers ``build_implicit_solver`` /
# ``build_step_controller`` (``aquakin.integrate._common``), the single source of
# truth this forward pass and ``_run_diffeqsolve`` both use -- so the two paths'
# per-step configuration cannot silently drift.


class _SavedTrajectory(NamedTuple):
    """The forward solve as the backward sweep reads it (a pytree, so it can be
    the residual of the custom VJP).

    ``ts`` / ``ys`` are diffrax's saved step times and post-step states, padded
    with ``inf`` past the last accepted step; ``idx`` places each save time in
    the combined trajectory ``[y0, ys]`` (``0`` is ``y0``, ``m >= 1`` the state
    after step ``m - 1``); ``ks`` holds each step's dense-output stage
    increments, or, for a low-memory solve, what each step began from (see
    :func:`_recording_step_start`), or ``None`` when neither is saved.
    """

    ts: jnp.ndarray
    ys: jnp.ndarray
    y0: jnp.ndarray
    params: jnp.ndarray
    idx: jnp.ndarray
    ks: Any

    def observed(self):
        """The states at the save times, shape ``(n_obs, n)``.

        Read from ``ys`` (or ``y0`` for a save time at the start) by index,
        without first stacking ``y0`` onto the whole step buffer, which would
        copy it.
        """
        from_steps = self.ys[jnp.maximum(self.idx - 1, 0)]
        return jnp.where((self.idx == 0)[:, None], self.y0[None, :], from_steps)

    def n_steps(self):
        """The accepted-step count: diffrax saves the accepted steps
        contiguously from index 0 and pads the tail with ``inf``."""
        return jnp.sum(jnp.isfinite(self.ts)).astype(jnp.int32)


@dataclass(frozen=True, eq=False)
class _ForwardSolve:
    """The adaptive forward solve both discrete adjoints walk back over.

    A robust adaptive diffrax solve of ``rhs`` with ``solver``, forced to land
    steps exactly on the save times (so each is a step boundary and the adjoint
    needs no interpolation). The PID controller core comes from the shared
    builder (so ``factormax`` and the tolerances track the forward path),
    wrapped in a ``ClipStepSizeController`` on the save times. With
    ``save_stages`` diffrax also stores each step's dense-output information,
    which for a Runge-Kutta solver carries the stage derivatives ``k``, so an
    ESDIRK backward rebuilds its stage values exactly instead of re-solving
    them by Newton (the dominant backward cost). ``step_ts`` are the sample
    times of the right-hand side's inputs
    (:func:`~aquakin.integrate._solver.sample_times`), which the steps land on
    as well, so a feature between two samples cannot be stepped over.
    """

    rhs: Callable
    solver: Any
    t_span: tuple[float, float]
    rtol: float
    atol: Any
    dt0: float
    max_steps: int
    save_stages: bool = False
    factormax: float | None = None
    save_step_starts: bool = False
    step_ts: Any = None

    @property
    def t0(self) -> float:
        """The start of the solve."""
        return float(self.t_span[0])

    def save_times(self, t_eval):
        """The save times: ``t_eval`` once checked, or the end time alone.

        Out-of-span or non-ascending save times would otherwise silently give
        ``inf`` or wrong values (the backward injects cotangents only at landed
        steps), so they are checked as the reactors check them.
        """
        t1 = float(self.t_span[1])
        if t_eval is not None:
            validate_t_eval(jnp.asarray(t_eval), self.t0, t1)
        return jnp.asarray([t1] if t_eval is None else t_eval, dtype=jnp.result_type(float))

    def run(self, y0, params, teval) -> _SavedTrajectory:
        """Solve from ``y0`` and keep what the backward sweep reads."""
        step_times = merged_step_times(teval, self.step_ts)
        controller = landing_controller(
            StepRecorder(build_step_controller(self.rtol, self.atol, factormax=self.factormax)),
            step_times,
        )
        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(lambda t, y, a: self.rhs(t, y, a)),
            self.solver,
            self.t0,
            float(self.t_span[1]),
            self.dt0,
            y0,
            args=params,
            stepsize_controller=controller,
            saveat=with_controller_state(
                diffrax.SaveAt(steps=True, dense=self.save_stages or self.save_step_starts)
            ),
            max_steps=self.max_steps,
            throw=False,
        )
        # A budget that runs out raises the step-budget message the other
        # solves raise, rather than Diffrax's generic one.
        status = solve_status(with_switches_passed(sol, step_times))
        sol = check_solve_result(status, sol, max_steps=self.max_steps, what=_WHAT)
        assert sol.ts is not None and sol.ys is not None, "SaveAt(steps=True) saves the steps"
        ks = None
        if self.save_stages:
            # Per-step stage derivatives k_j = f(Y_j), shape (max_steps, s, n).
            assert sol.interpolation is not None, "a stage-saving solve keeps its dense output"
            ks = sol.interpolation.infos["k"]
        elif self.save_step_starts:
            assert sol.interpolation is not None, "a step-start-saving solve keeps its dense output"
            ks = sol.interpolation.infos
        # Each save time lands exactly on a boundary, so searchsorted gives its
        # index in the combined trajectory [y0, step states].
        t_all = jnp.concatenate([jnp.array([self.t0], dtype=sol.ts.dtype), sol.ts])
        idx = jnp.searchsorted(t_all, teval, side="left")
        return _SavedTrajectory(sol.ts, sol.ys, y0, params, idx, ks)


class _ObservationSlots(NamedTuple):
    """The save times grouped by the step they land on.

    ``step`` lists the distinct steps the save times land on, ascending
    (``step[j]`` is the step after which slot ``j``'s state is taken; ``-1`` is
    the initial state), in its first ``n_slots`` entries; ``slot`` places each
    save time in one of them. Save times that share a step share a slot, so the
    backward sweep visits each slot once, in reverse, with a cursor rather than
    by a search or a mask over every save time.
    """

    slot: jnp.ndarray
    step: jnp.ndarray
    n_slots: jnp.ndarray

    @classmethod
    def from_idx(cls, idx):
        """Group the save times by ``idx``, their (ascending) positions in the
        combined trajectory ``[y0, ys]``."""
        new = jnp.concatenate([jnp.ones((1,), dtype=bool), idx[1:] != idx[:-1]])
        slot = jnp.cumsum(new) - 1
        step = jnp.zeros_like(idx).at[slot].set(idx - 1)
        return cls(slot, step, slot[-1] + 1)


def _adjoint_sweep(
    traj, step_adjoint, t0, lam_end, *, ybar=None, record=False, jacobian_builder=None
):
    """The discrete-adjoint backward recurrence over a saved forward solve.

    Walks the accepted steps from the last back to the first, carrying the
    state cotangent ``lam`` (started at ``lam_end``, the cotangent of the final
    state) and accumulating the parameter cotangent. At each step that a save
    time lands on, that save time's cotangent in ``ybar`` is added before the
    method's ``step_adjoint`` (one bounded transposed solve per stage) is
    applied. With ``ks`` saved, the step's stage increments are passed to
    ``step_adjoint`` as a trailing argument.

    The observation cotangents and the recorded cotangents are held per save
    time (:class:`_ObservationSlots`), never per step, so the sweep's memory
    scales with the number of save times rather than with the ``max_steps``
    buffer; a vectorized or ``jacrev`` sweep over many outputs multiplies only
    that. The pre-step state and the step width are read from ``ys`` / ``ts``
    by index inside the loop, so neither is copied.

    The loop is a :func:`jax.lax.fori_loop` bounded by the accepted-step count,
    not the allocated ``max_steps`` buffer, so the padded tail is never
    traversed and the cost tracks the real step count even when ``max_steps``
    is a loose upper bound. (A data-dependent loop bound is not itself
    reverse-differentiable, so the backward is not double-reverse-
    differentiable; second-order AD through the stiff solve is avoided
    elsewhere regardless.) A :func:`jax.lax.cond` gates each visited step, so a
    zero-width step (a save time landing on a boundary) skips the transposed
    solve while still carrying its cotangent.

    Parameters
    ----------
    traj : _SavedTrajectory
        The forward solve.
    step_adjoint : callable
        ``(y_prev, y_k, params, dt, lam[, ks_k]) -> (lam_prev, dparams, miss)``.
    t0 : float
        The start of the solve.
    lam_end : jnp.ndarray
        Cotangent of the final state, shape ``(n,)``.
    ybar : jnp.ndarray, optional
        Cotangents of the states at the save times, shape ``(n_obs, n)``; one
        at the start time is added to the returned ``lam0``.
    jacobian_builder : callable, optional
        The builder ``step_adjoint`` uses, which names the state of a miss.
    record : bool, optional
        Whether to record the cotangent of the state at each save time.

    Returns
    -------
    lam0 : jnp.ndarray
        Cotangent of the initial state, shape ``(n,)``.
    pbar : jnp.ndarray
        Cotangent of the parameters.
    lams : jnp.ndarray or None
        With ``record``, the cotangent of the state at each save time, shape
        ``(n_obs, n)``; otherwise ``None``.
    """
    ts, ys, ks = traj.ts, traj.ys, traj.ks
    slots = _ObservationSlots.from_idx(traj.idx)
    n_obs, n = traj.idx.shape[0], ys.shape[1]
    zero = jnp.zeros((n,), ys.dtype)
    # One summed cotangent per slot (save times sharing a step add up).
    slot_bar = None if ybar is None else jnp.zeros((n_obs, n), ys.dtype).at[slots.slot].add(ybar)

    def at_cursor(j, k):
        """The cursor's slot (clamped to a valid index) and whether step
        ``k`` is the one it lands on."""
        jc = jnp.maximum(j, 0)
        return jc, (j >= 0) & (slots.step[jc] == k)

    def visit(j, k, lam, lams):
        """Add the cotangent of the save time at step ``k`` (if any), record
        the resulting cotangent, and move the cursor past it."""
        jc, hit = at_cursor(j, k)
        if slot_bar is not None:
            lam = lam + jnp.where(hit, slot_bar[jc], zero)
        if record:
            row = jnp.where(hit, lam, lams[jc])
            lams = jax.lax.dynamic_update_slice(lams, row[None, :], (jc, jnp.zeros_like(jc)))
        return j - hit.astype(j.dtype), lam, lams

    def back_step(carry, k):
        lam, pbar, lams, j, miss = carry
        j, lam_k, lams = visit(j, k, lam, lams)
        # k < n_steps, so ts[k] is a real (finite) step time.
        km1 = jnp.maximum(k - 1, 0)
        dt = ts[k] - jnp.where(k > 0, ts[km1], t0)
        y_prev = jnp.where(k > 0, ys[km1], traj.y0)

        def do(_):
            stage_args = () if ks is None else (jax.tree.map(lambda a: a[k], ks),)
            lam_n, dpar, step_miss = step_adjoint(
                y_prev, ys[k], traj.params, dt, lam_k, *stage_args
            )
            return lam_n, pbar + dpar, miss.worst(step_miss)

        lam, pbar, miss = jax.lax.cond(dt > 0, do, lambda _: (lam_k, pbar, miss), None)
        return lam, pbar, lams, j, miss

    n_steps = traj.n_steps()
    lams0 = jnp.zeros((n_obs, n), ys.dtype) if record else None
    j0 = (slots.n_slots - 1).astype(slots.step.dtype)
    lam0, pbar, lams, j, miss = jax.lax.fori_loop(
        0,
        n_steps,
        lambda i, carry: back_step(carry, n_steps - 1 - i),
        (lam_end, jnp.zeros_like(traj.params), lams0, j0, pattern_miss.PatternMiss.none(ys.dtype)),
    )
    # The slot left, if any, is a save time at the start (step -1).
    _, lam0, lams = visit(j, -1, lam0, lams)
    if isinstance(jacobian_builder, pattern_miss.PatternedJacobian):
        pattern_miss.report_miss(miss, jacobian_builder.state_name)
    return lam0, pbar, (lams[slots.slot] if record else None)


def _discrete_adjoint_solve(forward, step_adjoint, y0, params, t_eval, jacobian_builder=None):
    """The states at ``t_eval`` with the exact discrete adjoint as their VJP.

    Shared by both solvers. The forward pass is ``forward`` (a
    :class:`_ForwardSolve`); the custom VJP is the exact discrete adjoint,
    evaluated by :func:`_adjoint_sweep` -- finite for stiff models at any step
    size, with no ``dtmax`` cap. The only per-method piece is
    ``step_adjoint(...) -> (lam_n, dpar, miss)``, the single-step transposed-solve
    body (implicit Euler inlines one solve on the post-step state ``y_k``;
    ESDIRK rebuilds its stages from the pre-step state and the saved stage
    derivatives).

    Returns
    -------
    jnp.ndarray
        The final state ``(n,)`` when ``t_eval`` is ``None``, else the states
        at ``t_eval``, ``(len(t_eval), n)``.
    """
    program_added()  # traced, and outside ``jax.jit`` compiled, on every call
    teval = forward.save_times(t_eval)

    @jax.custom_vjp
    def solve(y0_, params_):
        return forward.run(y0_, params_, teval).observed()

    def solve_fwd(y0_, params_):
        traj = forward.run(y0_, params_, teval)
        return traj.observed(), traj

    def solve_bwd(traj, ybar):  # ybar: (n_obs, n)
        # Each observation's cotangent enters the sweep at the step it lands
        # on (one at the start time goes straight to the initial state).
        lam_end = jnp.zeros((traj.ys.shape[1],), dtype=traj.ys.dtype)
        lam0, pbar, _ = _adjoint_sweep(
            traj,
            step_adjoint,
            forward.t0,
            lam_end,
            ybar=ybar,
            jacobian_builder=jacobian_builder,
        )
        return lam0, pbar

    solve.defvjp(solve_fwd, solve_bwd)
    out = solve(y0, params)
    return out[0] if t_eval is None else out


def _autonomize(rhs: Callable, y0: jnp.ndarray, t0: float):
    """Carry time in the state so a non-autonomous ``rhs(t, y, p)`` becomes an
    autonomous field on the augmented state ``[y; tau]`` with ``dtau/dt = 1``.

    The wrapped field reads the integration time from ``tau`` (the last state
    component) and ignores the solver's ``t`` argument, so the discrete adjoint --
    which evaluates the field with a fixed time argument -- still captures the
    exact ``df/dt`` dependence through ``tau``. This is the classical
    autonomization that makes the discrete-adjoint construction exact for a
    time-dependent right-hand side, with no change to the per-step recurrence.
    Returns ``(rhs_aug, y0_aug)``.
    """
    n = y0.shape[0]
    y0_aug = jnp.concatenate([y0, jnp.asarray([t0], dtype=y0.dtype)])

    def rhs_aug(t, y_aug, p):
        dy = rhs(y_aug[n], y_aug[:n], p)
        return jnp.concatenate([dy, jnp.ones((1,), dtype=y_aug.dtype)])

    return rhs_aug, y0_aug


def _augment_atol(atol):
    """Extend an absolute tolerance to the time-augmented state. A scalar tol
    broadcasts unchanged; an array tol gains one entry for the time component
    (reusing the last, since the linear ``tau`` is integrated exactly so its
    tolerance does not constrain the step)."""
    a = jnp.asarray(atol)
    if a.ndim == 0:
        return atol
    return jnp.concatenate([a, a[-1:]])


def _prepare_adjoint_problem(rhs, y0, t_span, atol, *, time_dependent, primal_rhs):
    """Set up the fields, state and tolerance both discrete-adjoint solvers integrate.

    With ``time_dependent`` the fields are autonomized (:func:`_autonomize`) and
    ``atol`` gains the time component (:func:`_augment_atol`). ``primal`` drives
    the forward solve and the ``df/dy`` stage work (it may cache a
    state-invariant sub-computation); ``rhs`` always supplies the ``df/dtheta``
    VJP, so ``primal`` is ``rhs`` when no ``primal_rhs`` is given.

    Returns
    -------
    tuple
        ``(rhs, primal, y0, atol)``, each augmented with time when
        ``time_dependent``.
    """
    if time_dependent:
        t0f = float(t_span[0])
        if primal_rhs is not None:
            primal_rhs = _autonomize(primal_rhs, y0, t0f)[0]
        rhs, y0 = _autonomize(rhs, y0, t0f)
        atol = _augment_atol(atol)
    primal = primal_rhs if primal_rhs is not None else rhs
    return rhs, primal, y0, atol


def implicit_euler_adjoint_solve(
    rhs: Callable,
    y0: jnp.ndarray,
    params: jnp.ndarray,
    t_span: tuple[float, float],
    t_eval: jnp.ndarray | None = None,
    *,
    rtol: float = _DEFAULT_RTOL,
    atol: float | jnp.ndarray = _DEFAULT_ATOL,
    dt0: float = _DEFAULT_DT0,
    max_steps: int = _DEFAULT_MAX_STEPS,
    time_dependent: bool = False,
    primal_rhs: Callable | None = None,
) -> jnp.ndarray:
    """Integrate over ``t_span`` with a cap-free discrete-adjoint reverse-mode rule.

    The forward pass is a robust adaptive implicit-Euler diffrax solve. The
    custom VJP is the exact discrete adjoint of that solve, evaluated by a
    backward scan of bounded transposed linear solves -- finite for stiff
    models at any step size, with no ``dtmax`` cap. The first-order ``s=1``
    special case of :func:`esdirk_adjoint_solve`; both share the
    :func:`_discrete_adjoint_solve` harness.

    Parameters
    ----------
    rhs : callable
        Vector field ``rhs(t, y, params) -> dy`` (the reactor RHS), differentiable
        in ``y`` and ``params``. A
        :class:`~aquakin.integrate._solver.SampledCallable` (inputs interpolated
        between samples) has the forward's steps land on its samples too.
    y0 : jnp.ndarray
        Initial state, shape ``(n,)``.
    params : jnp.ndarray
        Parameter vector, shape ``(n_params,)``.
    t_span : tuple of float
        ``(t0, t1)`` integration interval.
    t_eval : jnp.ndarray, optional
        Observation times at which to return the state. Must be strictly
        ascending and lie in ``(t0, t1]`` (a time equal to ``t0`` returns ``y0``).
        The forward is forced to step exactly onto these times so the adjoint is
        exact. ``None`` (default) returns only the final state.
    rtol, atol : float
        Forward-solve tolerances (the adaptive controller meets these; the
        adjoint is exact for whatever step sequence results). ``atol`` may
        also be a per-state array.
    dt0 : float
        Initial step.
    max_steps : int
        Maximum number of accepted steps (also the size of the saved trajectory
        the backward scan walks).
    time_dependent : bool, optional
        If ``False`` (default) the right-hand side is assumed autonomous, as the
        reaction RHS is for fixed conditions. If ``True`` the field's explicit
        time dependence (e.g. a time-varying influent) is handled exactly by
        carrying time in the state, so the gradient is exact through a transient
        solve. See :func:`_autonomize`.
    primal_rhs : callable, optional
        Fast alternate RHS for the forward solve and the ``df/dy`` Jacobian, while
        ``rhs`` supplies the ``df/dtheta`` vjp. See :func:`esdirk_adjoint_solve`
        for the full contract (it must match ``rhs`` in value and ``df/dy``; only
        the parameter derivative is taken from ``rhs``; ``stop_gradient`` any
        ``params``-derived value closed over). ``None`` uses ``rhs`` throughout.

    Returns
    -------
    jnp.ndarray
        If ``t_eval is None``, the final state ``y(t1)``, shape ``(n,)``.
        Otherwise the states at ``t_eval``, shape ``(len(t_eval), n)``. Either
        way the result carries the discrete-adjoint VJP w.r.t. ``y0`` and
        ``params``.
    """
    n0 = y0.shape[0]
    step_ts = sample_times(rhs)
    rhs, primal, y0, atol = _prepare_adjoint_problem(
        rhs, y0, t_span, atol, time_dependent=time_dependent, primal_rhs=primal_rhs
    )
    n = y0.shape[0]
    # Decoupled-Newton root finder from the shared builder (force_root_finder so
    # the supplied ImplicitEuler gets explicit tolerances for the step-clipping
    # controller), matching the forward path's per-stage Newton configuration.
    solver = build_implicit_solver(
        rtol, atol, solver=diffrax.ImplicitEuler(), force_root_finder=True
    )

    def step_adjoint(y_prev_k, y_k, params_, dt, lam_k):
        # Implicit Euler step y_{n+1} = y_n + dt f(y_{n+1}); its adjoint uses the
        # post-step state y_k. mu = (I - dt J^T)^{-1} lam_k, then the parameter
        # cotangent is dt (df/dtheta)^T mu. df/dy from ``primal`` (cached); the
        # df/dtheta vjp from ``rhs`` (recomputes any params-derived sub-term).
        Jf = jax.jacfwd(lambda y: primal(0.0, y, params_))(y_k)
        M = jnp.eye(n, dtype=y_k.dtype) - dt * Jf
        mu = solve_transposed(M, lam_k, y_k)
        _, vjp = jax.vjp(lambda q: rhs(0.0, y_k, q), params_)
        dpar = dt * vjp(mu)[0]
        return mu, dpar, pattern_miss.PatternMiss.none(mu.dtype)

    forward = _ForwardSolve(primal, solver, t_span, rtol, atol, dt0, max_steps, step_ts=step_ts)
    out = _discrete_adjoint_solve(forward, step_adjoint, y0, params, t_eval)
    return out[..., :n0] if time_dependent else out


# --- High-order ESDIRK discrete adjoint --------------------------------------
#
# The implicit-Euler adjoint above is first order. For accuracy parity with the
# reactors -- which integrate with a high-order ESDIRK (``Kvaerno3`` or
# ``Kvaerno5``) -- the same idea (robust diffrax forward + hand-written discrete adjoint) extends to a
# general s-stage ESDIRK. The forward saves each step's stage derivatives (diffrax
# dense output), so the backward reconstructs the stage values exactly by the
# Butcher linear combination and applies the transposed-stage recurrence -- no
# Newton recompute.
#
# An ESDIRK step over ``dt`` (autonomous f; our reaction RHS ignores t) is
#
#     Y_i = y_n + dt sum_{j<=i} A[i,j] f(Y_j),   k_i = f(Y_i),   i = 0..s-1
#     y_{n+1} = y_n + dt sum_i b_i k_i
#
# with A lower-triangular, A[0,0]=0 (explicit first stage) and A[i,i]=gamma. Its
# discrete adjoint, given the cotangent ``lam`` of y_{n+1}, sweeps the stages in
# reverse (i = s-1..0):
#
#     rhs_i  = dt b_i lam + dt sum_{j>i} A[j,i] Ybar_j
#     Ybar_i = (I - dt*gamma_i J_i^T)^{-1} J_i^T rhs_i          (bounded solve)
#     kappa_i = rhs_i + dt*gamma_i Ybar_i
#     theta_bar += (df/dtheta|Y_i)^T kappa_i
#     lam_n = lam + sum_i Ybar_i
#
# where J_i = df/dy|_{Y_i}. Each diagonal block ``I - dt*gamma_i J_i^T`` is the
# same well-conditioned (contractive) operator the forward stage inverts, so the
# cotangents stay bounded -- finite with no cap. For s=1, gamma=1 (implicit
# Euler) this reduces to lam_n = (I - dt J^T)^{-1} lam, matching the function
# above. (Sandu 2006; FATODE, Zhang & Sandu 2014.)


def has_esdirk_tableau(solver) -> bool:
    """Whether :func:`esdirk_adjoint_solve` can take ``solver`` (``None``: its default).

    Its backward pass reads the solver's one Butcher tableau with a diagonal
    (:func:`_esdirk_tableau`) and its forward pass gives the solver a root finder: what
    diffrax calls a diagonally implicit Runge--Kutta method. An explicit solver has no
    diagonal, ``ImplicitEuler`` no tableau and a split (IMEX) one two of them.
    """
    return solver is None or isinstance(solver, diffrax.AbstractDIRK)


def _esdirk_tableau(solver):
    """Extract (A, b, gamma_diag, n_stages) as JAX/numpy arrays from a diffrax
    ESDIRK solver's Butcher tableau (the full lower-triangular A with diagonal)."""
    t = solver.tableau
    s = int(t.num_stages)
    A = np.zeros((s, s))
    diag = np.asarray(t.a_diagonal, dtype=float)
    for i in range(s):
        A[i, i] = diag[i]
    for k, row in enumerate(t.a_lower):  # a_lower[k] is row k+1's sub-diagonal
        A[k + 1, : k + 1] = np.asarray(row, dtype=float)
    return jnp.asarray(A), jnp.asarray(np.asarray(t.b_sol, dtype=float)), diag, s


class _StepStart(diffrax.AbstractLocalInterpolation):
    """The dense output of a :func:`_step_start_recorder` step: what the step
    began from. diffrax builds one per step; the solve saves only its steps, so
    it is never evaluated, and it evaluates to zeros of the state's shape."""

    t0: Any
    t1: Any
    first: Any
    f0: Any

    def evaluate(self, t0, t1=None, left=True):
        del t0, t1, left
        return jnp.zeros_like(self.f0)


@functools.cache
def _step_start_recorder(cls):
    """A subclass of the diffrax solver class ``cls`` whose step saves, as its
    dense output, what the step began from rather than its stage increments.

    An FSAL solver (``Kvaerno3`` / ``Kvaerno5``) begins each step from the last
    stage of the step before, the chord iterate it stopped at, which differs
    from ``f(y_n)`` by the forward's Newton tolerance; that value is not
    recoverable from the saved states. Saving it (one state-sized vector per
    step, not the ``s`` the saved-stage path keeps) lets the low-memory
    backward replay each step exactly. One class per solver class, so a solve
    built again compiles nothing new.
    """

    class _RecordsStepStart(cls):
        interpolation_cls = _StepStart

        def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
            y1, error, _, state, result = super().step(
                terms, t0, t1, y0, args, solver_state, made_jump
            )
            first, f0 = solver_state  # an FSAL solver's state (_is_fsal)
            return y1, error, {"first": first | made_jump, "f0": f0}, state, result

    _RecordsStepStart.__name__ = _RecordsStepStart.__qualname__ = f"_RecordsStepStart{cls.__name__}"
    return _RecordsStepStart


def _is_fsal(solver):
    """Whether ``solver`` begins each step from the last stage of the step
    before (its tableau's FSAL property; the right-hand side here is a plain
    ``ODETerm``, which diffrax never treats as expensive). Every ESDIRK solver
    this module takes (``Kvaerno3`` / ``Kvaerno4`` / ``Kvaerno5``) is."""
    if not isinstance(solver, diffrax.AbstractRungeKutta):
        return False
    tableau = solver.tableau
    return isinstance(tableau, diffrax.ButcherTableau) and bool(tableau.fsal)


def _recording_step_start(solver):
    """``solver`` as an instance of :func:`_step_start_recorder` of its class."""
    fields = {f.name: getattr(solver, f.name) for f in dataclasses.fields(solver) if f.init}
    return _step_start_recorder(type(solver))(**fields)


@dataclass(frozen=True, eq=False)
class _EsdirkStages:
    """The per-step backward work of the ESDIRK discrete adjoint.

    ``primal`` supplies the stage values and the ``df/dy`` stage Jacobians (it
    may cache a state-invariant sub-computation); ``rhs`` always supplies the
    ``df/dtheta`` vjp. ``A`` is the full lower-triangular Butcher matrix, ``b``
    its weights and ``diag`` its diagonal, for ``s`` stages of an ``n``-state
    system. ``solver`` is the forward's own diffrax solver, whose step the
    low-memory backward replays.
    """

    rhs: Callable
    primal: Callable
    A: jnp.ndarray
    b: jnp.ndarray
    diag: jnp.ndarray
    n: int
    s: int
    jacobian_builder: Callable | None
    solver: Any

    def sweep(self, Ys, params_, dt, lam):
        """One backward step over the stages ``Ys``, shared by both the saved-stage
        and the low-memory recompute paths -- they differ ONLY in how ``Ys`` (the
        stage values) is obtained. Returns the cotangents of the step's start and of
        the parameters, and the pattern's miss.

        The df/dtheta vjps are from ``rhs`` (it recomputes what ``primal`` caches ->
        exact dM/dtheta). A Jacobian read off a sparsity pattern is checked: a
        pattern that misses an entry gives a finite, wrong cotangent. The same vjps
        give the exact products to check it by, and a step that misses is taken again
        with dense Jacobians. They are then taken over all stages at once, so that
        the repair adds one copy of the right-hand side to the program and not one
        per stage.
        """
        Js, Ybar, kappas = self.stage_cotangents(Ys, params_, dt, lam, self.jacobian_builder)
        if not isinstance(self.jacobian_builder, pattern_miss.PatternedJacobian):
            pbar = jnp.zeros_like(params_)
            for i in range(self.s - 1, -1, -1):
                _, vjp = jax.vjp(lambda q, y=Ys[i]: self.rhs(0.0, y, q), params_)
                pbar = pbar + vjp(kappas[i])[0]
            return lam + sum(Ybar), pbar, pattern_miss.PatternMiss.none(lam.dtype)

        def products(y, kappa):
            rate, vjp = jax.vjp(lambda y_, q: self.rhs(0.0, y_, q), y, params_)
            return rate, *vjp(kappa)

        rates, exacts, shares = jax.vmap(products)(Ys, jnp.stack(kappas))
        miss = pattern_miss.step_miss(Ys, rates, Js, jnp.stack(kappas), exacts)

        def again():
            _, Ybar, kappas = self.stage_cotangents(Ys, params_, dt, lam, None)
            return lam + sum(Ybar), jax.vmap(products)(Ys, jnp.stack(kappas))[2].sum(0)

        return pattern_miss.repaired(lam, (lam + sum(Ybar), shares.sum(0), miss), again)

    def stage_cotangents(self, Ys, params_, dt, lam, builder):
        """The transposed-stage recurrence: the stage Jacobians, each stage's share
        of the state's cotangent and the cotangent that multiplies its rate.

        Sweeps the stages in reverse applying the per-stage bounded transposed solve
        (I - dt*gamma_i J_i^T)^{-1}, an absent organism's part apart (its cotangent
        is no bound: :func:`~aquakin.integrate.exact_zeros.solve_transposed`). The df/dy stage Jacobians are from ``primal``
        (cached sub-computation) by ``builder``, dense without one."""
        A, b, diag, n, s = self.A, self.b, self.diag, self.n, self.s
        f = lambda y: self.primal(0.0, y, params_)
        Js = jax.vmap(jax.jacfwd(f) if builder is None else lambda Y: builder(f, Y))(Ys)
        # Filled from the last stage back, each before it is read.
        Ybar: list[Any] = [None] * s
        kappas: list[Any] = [None] * s
        for i in range(s - 1, -1, -1):
            rhs_i = dt * b[i] * lam
            for j in range(i + 1, s):
                rhs_i = rhs_i + dt * A[j, i] * Ybar[j]
            Ji = Js[i]
            M = jnp.eye(n) - dt * diag[i] * Ji
            Ybar[i] = solve_transposed(M, Ji.T @ rhs_i, Ys[i])
            kappas[i] = rhs_i + dt * diag[i] * Ybar[i]
        return Js, Ybar, kappas

    def replayed_stages(self, y_n, params_, dt, start):
        """The forward's stage increments of the step from ``y_n`` over ``dt``,
        by running that step again with the forward's own solver.

        ``start`` is what the forward saved of the step's beginning
        (:func:`_step_start_recorder`): whether the step evaluated its first
        stage afresh, and else the previous step's last stage it began from. The step is then the forward's arithmetic: the
        same first stage, predictor for each stage, Jacobian, chord iterations
        and stopping test, so the stages are those the forward computed (and the
        saved-stage path reads) to rounding, not the exact stage roots, which
        differ from them by the forward's Newton tolerance. The right-hand side
        is autonomous here (a time-dependent one carries time as a state), so
        the step is replayed over ``(0, dt)``: the step width is the forward's
        ``t1 - t0``, read from the same saved times.
        """
        term = diffrax.ODETerm(lambda t, y, a: self.primal(t, y, a))
        t0 = jnp.zeros((), dtype=jnp.result_type(dt))
        state = (start["first"], start["f0"])
        _, _, info, _, _ = self.solver.step(term, t0, dt, y_n, params_, state, made_jump=False)
        return jax.lax.stop_gradient(info["k"])

    def recomputed_step(self, y_prev_k, y_k, params_, dt, lam, start):
        """One step of the low-memory backward: replay the forward step for its
        stage increments, then take the saved-stage step with them. ``start``
        is the step's saved start."""
        ks = self.replayed_stages(y_prev_k, params_, dt, start)
        return self.saved_step(y_prev_k, y_k, params_, dt, lam, ks)

    def saved_step(self, y_prev_k, y_k, params_, dt, lam, ks):
        """One step of the saved-stage backward: reconstruct the stages from the
        saved dt-scaled stage increments ks (diffrax dense output) as
        Y_i = y_n + sum_j A[i,j]*k_j, with A the full lower-triangular Butcher
        matrix (dt already folded into k) -- exact, no Newton recompute. The
        post-step state y_k is unused."""
        Ys = y_prev_k[None, :] + (self.A @ ks)  # (s, n)
        return self.sweep(Ys, params_, dt, lam)


@dataclass(frozen=True)
class _EsdirkOptions:
    """The keyword options of :func:`esdirk_adjoint_solve`, with its defaults.

    One record of them, so :func:`esdirk_adjoint_solve` and
    :func:`esdirk_adjoint_trajectory` set up the same problem from the same
    options (the latter takes them as keywords and refuses an unknown one).
    """

    solver: diffrax.AbstractSolver | None = None
    order: int = 5
    rtol: float = _DEFAULT_RTOL
    atol: float | jnp.ndarray = _DEFAULT_ATOL
    dt0: float = _DEFAULT_DT0
    max_steps: int = _DEFAULT_MAX_STEPS
    time_dependent: bool = False
    primal_rhs: Callable | None = None
    jacobian_builder: Callable | None = None
    forward_root_finder: object | None = None
    factormax: float | None = None
    low_memory: bool = False


def _esdirk_problem(rhs, y0, t_span, options: _EsdirkOptions):
    """The forward solve and the per-step adjoint of an ESDIRK discrete adjoint.

    Returns
    -------
    forward : _ForwardSolve
        The adaptive forward solve.
    step_adjoint : callable
        The single-step transposed-stage recurrence (saved stages, or the
        low-memory replay of each forward step).
    y0 : jnp.ndarray
        The initial state the forward integrates: ``y0`` with the time
        component appended when ``options.time_dependent``.
    """
    step_ts = sample_times(rhs)
    rhs, primal, y0, atol = _prepare_adjoint_problem(
        rhs,
        y0,
        t_span,
        options.atol,
        time_dependent=options.time_dependent,
        primal_rhs=options.primal_rhs,
    )
    # Build the forward solver from the SHARED single-source-of-truth helper, so
    # it tracks the forward path's per-step configuration (decoupled Newton, a
    # colored root finder, the ESDIRK order) and the two paths cannot drift.
    # ``force_root_finder`` injects explicit root-finder tolerances even into a
    # supplied solver (e.g. the cheaper Kvaerno3), which the step-clipping
    # controller requires. A ``forward_root_finder`` is the colored
    # ``ColoredVeryChord`` for the *autonomized* forward RHS (the solve here
    # integrates ``[y; tau]`` when ``time_dependent``); its superset pattern is
    # exact and a missed coupling only costs steps (the forward chord
    # self-corrects), so it never affects the result.
    solver = build_implicit_solver(
        options.rtol,
        atol,
        order=options.order,
        solver=options.solver,
        colored_root_finder=options.forward_root_finder,
        force_root_finder=True,
    )
    A, b, diag_np, s = _esdirk_tableau(solver)
    stages = _EsdirkStages(
        rhs,
        primal,
        A,
        b,
        jnp.asarray(diag_np),
        y0.shape[0],
        s,
        options.jacobian_builder,
        solver,
    )
    if options.low_memory and not _is_fsal(solver):
        raise ValueError(
            f"low_memory=True replays each step from where the solver began it, "
            f"which needs an FSAL solver such as Kvaerno3 or Kvaerno5; "
            f"{type(solver).__name__} is not one. Use low_memory=False."
        )
    if options.low_memory and isinstance(solver, ReusedJacobianKvaerno3):
        raise ValueError(LOW_MEMORY_NOT_REUSE)
    forward = _ForwardSolve(
        primal,
        _recording_step_start(solver) if options.low_memory else solver,
        t_span,
        options.rtol,
        atol,
        options.dt0,
        options.max_steps,
        save_stages=not options.low_memory,
        factormax=options.factormax,
        save_step_starts=options.low_memory,
        step_ts=step_ts,
    )
    step_adjoint = stages.recomputed_step if options.low_memory else stages.saved_step
    return forward, step_adjoint, y0


def esdirk_adjoint_solve(
    rhs: Callable,
    y0: jnp.ndarray,
    params: jnp.ndarray,
    t_span: tuple[float, float],
    t_eval: jnp.ndarray | None = None,
    *,
    solver: diffrax.AbstractSolver | None = None,
    order: int = 5,
    rtol: float = _DEFAULT_RTOL,
    atol: float | jnp.ndarray = _DEFAULT_ATOL,
    dt0: float = _DEFAULT_DT0,
    max_steps: int = _DEFAULT_MAX_STEPS,
    time_dependent: bool = False,
    primal_rhs: Callable | None = None,
    jacobian_builder: Callable | None = None,
    forward_root_finder: object | None = None,
    factormax: float | None = None,
    low_memory: bool = False,
) -> jnp.ndarray:
    """Cap-free reverse-mode gradient through a high-order ESDIRK solve.

    Like :func:`implicit_euler_adjoint_solve` but the forward uses a high-order
    ESDIRK method (:class:`diffrax.Kvaerno5` by default, or the ``order`` /
    ``solver`` the caller passes -- :func:`~aquakin.calibrate` and
    ``Plant.solve`` pass their integrator's, whose default is ``Kvaerno3``), and
    the backward is the transposed-stage discrete adjoint of that method. The
    forward saves each step's stage derivatives via diffrax dense output, so the
    backward reconstructs the stage values exactly by the Butcher linear
    combination ``Y_i = y_n + sum_j A[i,j]*k_j`` (the dense-output ``k`` is the
    dt-scaled stage increment) -- no Newton recompute, which
    was the dominant backward cost -- then the per-stage transposed solves
    accumulate the gradient. Finite for stiff models with no ``dtmax`` cap.

    Trades memory for compute with ``low_memory=True`` (see below): the forward
    then stores only the step states (not the dense-output stage buffer, ~``s``x
    the trajectory) and the backward runs each step again for its stages.

    Parameters
    ----------
    rhs, y0, params, t_span, t_eval, rtol, atol, dt0, max_steps
        As for :func:`implicit_euler_adjoint_solve`.
    solver : diffrax.AbstractSolver, optional
        The ESDIRK forward solver; must expose a Butcher ``tableau``. Overrides
        ``order``. ``None`` (default) builds the canonical solver of ``order``.
    order : {3, 5}, optional
        The ESDIRK order built when ``solver`` is ``None``: ``5`` (default)
        -> :class:`diffrax.Kvaerno5`, ``3`` -> :class:`diffrax.Kvaerno3`. This
        default differs from :class:`~aquakin.IntegratorConfig`'s ``order=3``; a
        caller that follows a reactor or plant passes that order explicitly.
    factormax : float, optional
        Cap on the PID controller's per-step growth factor. ``None`` (default)
        keeps the diffrax default.
    time_dependent : bool, optional
        If ``False`` (default) the right-hand side is taken to be autonomous (the
        reaction RHS is, for fixed conditions), so the backward pass evaluates it
        with a fixed time argument and the stage times do not enter. If ``True``
        the field's explicit time dependence (e.g. a time-varying influent) is
        handled exactly by carrying time in the state (:func:`_autonomize`), so
        the gradient is exact through a transient solve.
    primal_rhs : callable, optional
        An alternate right-hand side used for the **forward solve and the
        ``df/dy`` stage Jacobians** -- everything except
        the ``df/dtheta`` parameter vjp, which always uses ``rhs``. It must
        produce the *same values and the same ``df/dy``* as ``rhs`` (so the
        trajectory and the state-cotangent recurrence are unchanged); only the
        *parameter* derivative is taken from ``rhs``. The use case is a RHS with a
        state-invariant but parameter-dependent sub-computation that is expensive
        to repeat -- e.g. a plant's recycle map ``M(params)`` -- which can be
        evaluated **once** and reused for every Jacobian/stage call here, while
        ``rhs`` (which recomputes it) still supplies the exact ``dM/dtheta`` in the
        one place it is needed (the parameter vjp). Because the discrete adjoint
        takes its *entire* parameter gradient from that vjp and uses the stages /
        Jacobians only to propagate the *state* cotangent, the result is the exact
        gradient -- bit-identical to using ``rhs`` everywhere when the cached
        sub-computation equals the recomputed one. The caller MUST
        :func:`jax.lax.stop_gradient` any ``params``-derived value it closes over
        in ``primal_rhs`` (otherwise the closed-over tracer escapes the custom
        VJP). ``None`` (default) uses ``rhs`` for everything (the historic path).
    jacobian_builder : callable, optional
        Builder ``(f, y) -> J`` for the per-stage ``df/dy`` Jacobian used in the
        backward pass (built once per reconstructed stage, for the transposed-
        stage solves), where ``f`` is the (autonomized) ``primal`` right-hand at
        fixed parameters. ``None`` (default) builds the **dense** Jacobian with
        ``jax.jacfwd`` (the historic path, bit-identical). A sparsity-**colored**
        builder -- one Jacobian-vector product per color instead of one per state
        -- cuts the dominant backward cost for a large, block-sparse plant: the
        backward is ~80% Jacobian builds. The builder MUST return a ``J`` equal to
        the dense Jacobian (the colored construction is exact when its sparsity
        pattern is a superset of the true nonzeros; the caller guards this at the
        start state and falls back to dense on a mismatch), so the discrete
        adjoint -- and the gradient -- is unchanged. Affects only the backward
        Jacobian build; the forward solve and the parameter vjp are untouched.
    low_memory : bool, optional
        Trade memory for compute in the backward pass. ``False`` (default) saves
        each forward step's dense-output stage increments and reconstructs the
        stages by the Butcher linear combination -- fast, but the saved buffer is
        ``~s``x the trajectory (shape ``(max_steps, s, n)``). ``True`` instead
        stores the step states and, for each step, the one state-sized vector
        it began from (an FSAL solver's last stage of the step before), and
        **replays** each forward step in the backward pass (the forward's own
        solver step, from the saved pre-step state over the saved step width),
        so the ``(max_steps, s, n)`` dense buffer is never allocated. The replay repeats the forward's predictor,
        Jacobian, chord iterations and stopping test, so its stages are the
        forward's to rounding; the cost is roughly one more forward step per
        step. Each mode's gradient is the exact discrete adjoint of its own
        forward solve, but the forward program differs between the modes (it
        saves different per-step output), and a different compiled program can
        round differently. Where that changes which steps the adaptive
        controller accepts, the two forward solves, and so the two gradients,
        differ by about the solver tolerance. Use it
        when the dense-stage buffer is the binding memory constraint (a long,
        large-state plant solve).

    Returns
    -------
    jnp.ndarray
        Final state ``(n,)`` if ``t_eval is None``, else states at ``t_eval``
        ``(len(t_eval), n)``; carries the discrete-adjoint VJP w.r.t. ``y0`` and
        ``params``.
    """
    options = _EsdirkOptions(
        solver=solver,
        order=order,
        rtol=rtol,
        atol=atol,
        dt0=dt0,
        max_steps=max_steps,
        time_dependent=time_dependent,
        primal_rhs=primal_rhs,
        jacobian_builder=jacobian_builder,
        forward_root_finder=forward_root_finder,
        factormax=factormax,
        low_memory=low_memory,
    )
    forward, step_adjoint, y0_solved = _esdirk_problem(rhs, y0, t_span, options)
    out = _discrete_adjoint_solve(
        forward, step_adjoint, y0_solved, params, t_eval, jacobian_builder
    )
    return out[..., : y0.shape[0]] if time_dependent else out


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class AdjointTrajectory:
    """The adjoint (costate) trajectory of an output, from :func:`esdirk_adjoint_trajectory`.

    ``lam[i]`` is the derivative of the output with respect to the state at
    ``t[i]``: how much a change in the state at that time moves the output at
    the end of the solve. It is the exact derivative of the discrete solve.

    Attributes
    ----------
    t : jnp.ndarray
        The save times, shape ``(n_obs,)``.
    states : jnp.ndarray
        The forward solution at ``t``, shape ``(n_obs, n)``.
    lam : jnp.ndarray
        The adjoint at ``t``: shape ``(n_obs, n)`` for one output, or
        ``(m, n_obs, n)`` for ``m`` outputs. At the end time it is the output's
        cotangent; at the start time it equals ``y0_grad``.
    y0_grad : jnp.ndarray
        The derivative of the output with respect to the initial state: shape
        ``(n,)``, or ``(m, n)``.
    params_grad : jnp.ndarray
        The derivative of the output with respect to the parameters: shape
        ``(n_params,)``, or ``(m, n_params)``.
    """

    t: jnp.ndarray
    states: jnp.ndarray
    lam: jnp.ndarray
    y0_grad: jnp.ndarray
    params_grad: jnp.ndarray


def _final_cotangent(cotangent, y_end):
    """The cotangent of the final state: ``cotangent`` itself, or the gradient
    (Jacobian, for a vector output) of a callable output at ``y_end``.

    Raises
    ------
    ValueError
        If it is not of shape ``(n,)`` or ``(m, n)``.
    """
    n = y_end.shape[0]
    if callable(cotangent):
        c = jax.jacrev(cotangent)(y_end)
    else:
        c = jnp.asarray(cotangent, dtype=y_end.dtype)
    if c.ndim not in (1, 2) or c.shape[-1] != n:
        raise ValueError(
            f"the output's cotangent must have shape ({n},) or (m, {n}) for a "
            f"{n}-state system; got {tuple(c.shape)}."
        )
    return c


def esdirk_adjoint_trajectory(
    rhs: Callable,
    y0: jax.typing.ArrayLike,
    params: jax.typing.ArrayLike,
    t_span: tuple[float, float],
    t_eval: jax.typing.ArrayLike,
    cotangent: jax.typing.ArrayLike | Callable,
    **options,
) -> AdjointTrajectory:
    """The adjoint trajectory ``lam(t) = dg/dy(t)`` of an output at the end of a solve.

    For an output ``g`` of the final state ``y(t1)``, ``lam(t)`` is the
    derivative of ``g`` with respect to the state at an earlier time ``t``: how
    strongly, and after what delay, each state influences the output. This
    runs the forward solve and the backward sweep of
    :func:`esdirk_adjoint_solve` once and records the state cotangent the sweep
    already carries as it crosses each of ``t_eval``, so it is the exact
    derivative of the discrete solve, finite for a stiff system with no
    ``dtmax`` cap. The parameter and initial-state gradients come with it.

    Several outputs share one forward solve: give their cotangents as the rows
    of an ``(m, n)`` array (or a callable returning an ``(m,)`` vector) and the
    backward sweep runs once per row.

    Parameters
    ----------
    rhs : callable
        Vector field ``rhs(t, y, params) -> dy``, as for
        :func:`esdirk_adjoint_solve`.
    y0 : jax.typing.ArrayLike
        Initial state, shape ``(n,)``.
    params : jax.typing.ArrayLike
        Parameter vector, shape ``(n_params,)``.
    t_span : tuple of float
        ``(t0, t1)``; the output is read at ``t1``.
    t_eval : jax.typing.ArrayLike
        The times at which to record ``lam``: strictly ascending, in
        ``[t0, t1]``. The forward lands a step on each.
    cotangent : jax.typing.ArrayLike or callable
        The output: the cotangent ``dg/dy(t1)``, shape ``(n,)`` (or ``(m, n)``
        for ``m`` outputs), or a callable ``g(y_t1)`` returning a scalar (or an
        ``(m,)`` vector) whose gradient at the solved final state is used.
    **options
        The keyword options of :func:`esdirk_adjoint_solve` (``solver``,
        ``order``, ``rtol``, ``atol``, ``dt0``, ``max_steps``,
        ``time_dependent``, ``primal_rhs``, ``jacobian_builder``,
        ``forward_root_finder``, ``factormax`` and ``low_memory``), with the
        same defaults.

    Returns
    -------
    AdjointTrajectory
        The save times, the states there, ``lam`` and the initial-state and
        parameter gradients.

    Raises
    ------
    TypeError
        If an option is not one of :func:`esdirk_adjoint_solve`'s.
    ValueError
        If ``t_eval`` is out of ``t_span`` or not ascending, or the cotangent
        has the wrong shape.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from aquakin import esdirk_adjoint_trajectory
    >>> rhs = lambda t, y, p: -p[0] * y
    >>> out = esdirk_adjoint_trajectory(
    ...     rhs, jnp.array([1.0]), jnp.array([0.5]), (0.0, 2.0),
    ...     jnp.array([0.0, 1.0, 2.0]), jnp.array([1.0]), rtol=1e-10, atol=1e-12,
    ... )
    >>> [round(float(v), 6) for v in out.lam[:, 0]]  # exp(-0.5 (2 - t))
    [0.367879, 0.606531, 1.0]
    """
    settings = _EsdirkOptions(**options)
    y0 = jnp.asarray(y0)
    params = jnp.asarray(params)
    n0 = y0.shape[0]
    forward, step_adjoint, y0_solved = _esdirk_problem(rhs, y0, t_span, settings)
    teval = forward.save_times(jnp.asarray(t_eval))
    traj = forward.run(y0_solved, params, teval)
    c = _final_cotangent(cotangent, traj.ys[traj.n_steps() - 1][:n0])
    # The time component carried by an autonomized solve is not an output.
    extra = y0_solved.shape[0] - n0
    lam_end = jnp.pad(c, [(0, 0)] * (c.ndim - 1) + [(0, extra)]).astype(traj.ys.dtype)

    def sweep(lam_end_):
        lam0, pbar, lams = _adjoint_sweep(
            traj,
            step_adjoint,
            forward.t0,
            lam_end_,
            record=True,
            jacobian_builder=settings.jacobian_builder,
        )
        assert lams is not None, "a recording sweep returns the recorded cotangents"
        return lams[:, :n0], lam0[:n0], pbar

    lam, y0_grad, params_grad = sweep(lam_end) if c.ndim == 1 else jax.vmap(sweep)(lam_end)
    return AdjointTrajectory(
        t=teval,
        states=traj.observed()[:, :n0],
        lam=lam,
        y0_grad=y0_grad,
        params_grad=params_grad,
    )
