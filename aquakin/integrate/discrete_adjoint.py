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
trajectory) for a per-step stage recompute in the backward pass, for when the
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

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import diffrax
import jax
import jax.numpy as jnp
import numpy as np

from aquakin.integrate._common import (
    build_implicit_solver,
    build_step_controller,
    validate_t_eval,
)
from aquakin.integrate._solver import check_solve_result

# Shared forward-solve defaults for both discrete-adjoint solvers.
_DEFAULT_RTOL = 1e-6  # PID controller relative tolerance
_DEFAULT_ATOL = 1e-9  # PID controller absolute tolerance
_DEFAULT_DT0 = 1e-6  # initial step (the adaptive controller grows it)
_DEFAULT_MAX_STEPS = 200_000  # saved-trajectory buffer the backward scan walks
_DEFAULT_NEWTON_ITERS = 12  # per-stage Newton iters when low_memory recomputes stages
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


def _discrete_adjoint_solve(
    rhs,
    y0,
    params,
    t_span,
    t_eval,
    *,
    solver,
    step_adjoint,
    rtol,
    atol,
    dt0,
    max_steps,
    save_stages=False,
    factormax=None,
):
    """Shared forward + discrete-adjoint backward harness for both solvers.

    The forward pass is a robust adaptive diffrax solve with ``solver``, forced
    to land steps exactly on the observation times (so each is a step boundary
    and the adjoint needs no interpolation). The custom VJP is the exact
    discrete adjoint, evaluated by a backward recurrence of bounded transposed
    solves -- finite for stiff models at any step size, with no ``dtmax`` cap.

    Everything here is method-independent; the only per-method piece is
    ``step_adjoint(...) -> (lam_n, dpar)``, the single-step transposed-solve body
    (implicit Euler inlines one solve on the post-step state ``y_k``; ESDIRK
    reconstructs its stages from the pre-step state and the saved stage
    derivatives). With ``save_stages=True`` the forward stores each step's
    dense-output stage derivatives ``k`` and the driver passes them as a trailing
    argument to ``step_adjoint`` (so the ESDIRK body needs no Newton recompute).
    The backward runs as a :func:`jax.lax.fori_loop` bounded by the actual
    accepted-step count (``sum(isfinite(ts))``), not the allocated ``max_steps``
    buffer -- diffrax saves the accepted steps contiguously from index 0, so the
    padded tail is never traversed and the backward cost tracks the real step
    count even when ``max_steps`` is a loose upper bound. A :func:`jax.lax.cond`
    still gates each visited step so a zero-width step (e.g. a save time landing
    on a boundary) skips the transposed solve while still carrying its cotangent.
    """
    t0, t1 = float(t_span[0]), float(t_span[1])
    n = y0.shape[0]
    final_only = t_eval is None
    if not final_only:
        # Out-of-span / non-ascending save times otherwise silently return inf /
        # wrong values (the backward scan injects cotangents only at landed
        # steps), poisoning any downstream loss. Validate as the reactors do.
        validate_t_eval(jnp.asarray(t_eval), t0, t1)
    teval = jnp.asarray([t1] if final_only else t_eval, dtype=jnp.result_type(float))

    term = diffrax.ODETerm(lambda t, y, a: rhs(t, y, a))
    # The PID controller core comes from the shared builder (so factormax / the
    # tolerances track the forward path), wrapped in a ClipStepSizeController that
    # forces steps to land on the observation times -- so each is a step boundary
    # and the discrete adjoint needs no interpolation.
    controller = diffrax.ClipStepSizeController(
        build_step_controller(rtol, atol, factormax=factormax), step_ts=teval
    )

    # ``dense=save_stages`` makes diffrax also store each step's dense-output
    # info, which for a Runge-Kutta solver carries the stage derivatives ``k`` --
    # so an ESDIRK backward can reconstruct its stage values exactly instead of
    # re-solving them by Newton (the dominant backward cost).
    saveat = diffrax.SaveAt(steps=True, dense=save_stages)

    def _forward(y0_, params_):
        sol = diffrax.diffeqsolve(
            term,
            solver,
            t0,
            t1,
            dt0,
            y0_,
            args=params_,
            stepsize_controller=controller,
            saveat=saveat,
            max_steps=max_steps,
            throw=False,
        )
        # A budget that runs out raises the step-budget message the other
        # solves raise, rather than Diffrax's generic one.
        return check_solve_result(sol.result, sol, max_steps=max_steps, what=_WHAT)

    def _extract(sol, y0_):
        # Combined trajectory [y0, step states] at times [t0, step times]; each
        # t_eval lands exactly on a boundary, so searchsorted gives the index.
        t_all = jnp.concatenate([jnp.array([t0], dtype=sol.ts.dtype), sol.ts])
        y_all = jnp.concatenate([y0_[None, :], sol.ys], axis=0)
        idx = jnp.searchsorted(t_all, teval, side="left")
        return y_all[idx], idx

    @jax.custom_vjp
    def solve(y0_, params_):
        return _extract(_forward(y0_, params_), y0_)[0]

    def solve_fwd(y0_, params_):
        sol = _forward(y0_, params_)
        ys_eval, idx = _extract(sol, y0_)
        if save_stages:
            # Per-step stage derivatives k_j = f(Y_j), shape (max_steps, s, n).
            assert sol.interpolation is not None, "a stage-saving solve keeps its dense output"
            ks = sol.interpolation.infos["k"]
            return ys_eval, (sol.ts, sol.ys, y0_, params_, idx, ks)
        return ys_eval, (sol.ts, sol.ys, y0_, params_, idx)

    def solve_bwd(res, ybar):
        if save_stages:
            ts, ys, y0_, params_, idx, ks = res  # ybar: (n_obs, n)
        else:
            ts, ys, y0_, params_, idx = res
        K = ts.shape[0]
        valid = jnp.isfinite(ts)
        t_prev = jnp.concatenate([jnp.array([t0], dtype=ts.dtype), ts[:-1]])
        dts = ts - t_prev
        y_prev = jnp.concatenate([y0_[None, :], ys[:-1]], axis=0)

        # Distribute observation cotangents: idx==0 -> y0 directly; idx==m>=1 ->
        # the state produced by step m-1.
        injected = jnp.zeros((K, n), dtype=ys.dtype)
        ybar0_obs = jnp.zeros((n,), dtype=ys.dtype)
        for i in range(teval.shape[0]):
            step_idx = jnp.maximum(idx[i] - 1, 0)
            injected = injected.at[step_idx].add(jnp.where(idx[i] >= 1, ybar[i], 0.0))
            ybar0_obs = ybar0_obs + jnp.where(idx[i] == 0, ybar[i], 0.0)

        def back_step(carry, k):
            lam, pbar = carry
            ok = valid[k] & (dts[k] > 0)
            lam_k = lam + injected[k]  # add this step's observation cotangent

            def do(_):
                if save_stages:
                    lam_n, dpar = step_adjoint(y_prev[k], ys[k], params_, dts[k], lam_k, ks[k])
                else:
                    lam_n, dpar = step_adjoint(y_prev[k], ys[k], params_, dts[k], lam_k)
                return lam_n, pbar + dpar

            return jax.lax.cond(ok, do, lambda _: (lam_k, pbar), None)

        # diffrax saves accepted steps contiguously from index 0 and pads the tail
        # with inf, so the real steps are exactly indices 0..n_steps-1. The backward
        # recurrence is serial, so a ``fori_loop`` bounded by the actual step count
        # (a traced bound, lowered to a ``while_loop``) walks ONLY the real steps,
        # descending k = n_steps-1..0 -- the same order, on the same steps, as a
        # static scan over the whole buffer visited its non-padded slots. The padded
        # slots are exact no-ops (their injected cotangent is zero and the step
        # adjoint is gated off), so dropping them is bit-identical: it only removes
        # the ``max_steps - n_steps`` trivial iterations, which dominate the walk
        # when ``max_steps`` is sized as a loose upper bound on the step count. (A
        # data-dependent loop bound is not itself reverse-differentiable, so the
        # backward is no longer double-reverse-differentiable; second-order AD
        # through the stiff solve is avoided elsewhere regardless.)
        n_steps = jnp.sum(valid).astype(jnp.int32)
        lam0, pbar = jax.lax.fori_loop(
            0,
            n_steps,
            lambda i, carry: back_step(carry, n_steps - 1 - i),
            (jnp.zeros((n,), dtype=ys.dtype), jnp.zeros_like(params_)),
        )
        return lam0 + ybar0_obs, pbar

    solve.defvjp(solve_fwd, solve_bwd)
    out = solve(y0, params)
    return out[0] if final_only else out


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
        in ``y`` and ``params``.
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
        mu = jnp.linalg.solve(M.T, lam_k)
        _, vjp = jax.vjp(lambda q: rhs(0.0, y_k, q), params_)
        dpar = dt * vjp(mu)[0]
        return mu, dpar

    out = _discrete_adjoint_solve(
        primal,
        y0,
        params,
        t_span,
        t_eval,
        solver=solver,
        step_adjoint=step_adjoint,
        rtol=rtol,
        atol=atol,
        dt0=dt0,
        max_steps=max_steps,
    )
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


def _is_singly_diagonal_esdirk(diag):
    """Whether ``diag`` (the Butcher diagonal ``a_diagonal``) has the singly-
    diagonal ESDIRK shape the low-memory stage recompute assumes: an explicit
    first stage (``gamma_0 = 0``) and a single constant positive implicit
    coefficient ``gamma`` on the remaining stages. True for ``Kvaerno3`` /
    ``Kvaerno5``; any other tableau takes the saved-stage path instead, so the
    low-memory option never silently mis-handles an exotic solver."""
    diag = np.asarray(diag, dtype=float)
    if diag.size == 0 or diag[0] != 0.0:
        return False
    implicit = diag[1:]
    return bool(implicit.size and np.all(implicit > 0.0) and np.allclose(implicit, implicit[0]))


def _use_low_memory(low_memory, diag_np):
    """Whether to take the low-memory stage recompute: asked for, and the
    tableau has the singly-diagonal ESDIRK shape it assumes (KV3/KV5). Any other
    tableau falls back to the saved-stage path with a ``RuntimeWarning``, so
    genericity over an exotic solver is never silently broken."""
    use_low_memory = low_memory and _is_singly_diagonal_esdirk(diag_np)
    if low_memory and not use_low_memory:
        warnings.warn(
            "low_memory=True needs a singly-diagonal ESDIRK tableau (explicit "
            "first stage, constant implicit gamma); this solver is not one, so "
            "the saved-stage path is used instead.",
            RuntimeWarning,
            stacklevel=3,
        )
    return use_low_memory


@dataclass(frozen=True, eq=False)
class _EsdirkStages:
    """The per-step backward work of the ESDIRK discrete adjoint.

    ``primal`` supplies the stage values and the ``df/dy`` stage Jacobians (it
    may cache a state-invariant sub-computation); ``rhs`` always supplies the
    ``df/dtheta`` vjp. ``A`` is the full lower-triangular Butcher matrix, ``b``
    its weights and ``diag`` / ``diag_np`` its diagonal, for ``s`` stages of an
    ``n``-state system.
    """

    rhs: Callable
    primal: Callable
    A: jnp.ndarray
    b: jnp.ndarray
    diag_np: np.ndarray
    diag: jnp.ndarray
    n: int
    s: int
    jacobian_builder: Callable | None
    newton_iters: int

    def build_jac(self, f, y):
        """The df/dy stage Jacobian: dense ``jacfwd`` by default, or the caller's
        sparsity-colored builder ``(f, y) -> J``. ``jacobian_builder is None`` is
        a trace-time Python branch, so the dense path is bit-identical to the
        historic code. ``J`` must equal the dense Jacobian (the colored builder
        carries a superset sparsity pattern, guarded by the caller)."""
        if self.jacobian_builder is None:
            return jax.jacfwd(f)(y)
        return self.jacobian_builder(f, y)

    def sweep(self, Ys, params_, dt, lam):
        """The transposed-stage discrete-adjoint recurrence, shared by both the
        saved-stage and the low-memory recompute paths -- they differ ONLY in
        how ``Ys`` (the stage values) is obtained. Sweeps the stages in reverse
        applying the per-stage bounded transposed solve
        (I - dt*gamma_i J_i^T)^{-1} and accumulating the parameter cotangent.
        df/dy stage Jacobians from ``primal`` (cached sub-computation); the
        df/dtheta vjp below from ``rhs`` (recomputes it -> exact dM/dtheta)."""
        A, b, diag, n, s = self.A, self.b, self.diag, self.n, self.s
        f = lambda y: self.primal(0.0, y, params_)
        Js = jax.vmap(lambda Y: self.build_jac(f, Y))(Ys)
        # Filled from the last stage back, each before it is read.
        Ybar: list[Any] = [None] * s
        pbar = jnp.zeros_like(params_)
        for i in range(s - 1, -1, -1):
            rhs_i = dt * b[i] * lam
            for j in range(i + 1, s):
                rhs_i = rhs_i + dt * A[j, i] * Ybar[j]
            Ji = Js[i]
            M = jnp.eye(n) - dt * diag[i] * Ji.T
            Ybar_i = jnp.linalg.solve(M, Ji.T @ rhs_i)
            Ybar[i] = Ybar_i
            kappa = rhs_i + dt * diag[i] * Ybar_i
            _, vjp = jax.vjp(lambda q: self.rhs(0.0, Ys[i], q), params_)
            pbar = pbar + vjp(kappa)[0]
        lam_n = lam + sum(Ybar)
        return lam_n, pbar

    def stages(self, y_n, params_, dt):
        """Re-solve the ESDIRK stage values Y_i forward from the pre-step state.

        Each stage solves Y_i = pred_i + dt*gamma_i f(Y_i) by Newton (the
        explicit first stage, gamma_i=0, solves trivially). The stage operator
        I - dt*gamma_i J is the same well-conditioned one the forward inverts,
        so the fixed Newton scan converges to machine precision at the steps the
        adaptive forward selects -- the reconstruction matches the saved-stage
        path. Uses ``primal`` (the stage VALUES need only the correct f / df-dy).
        """
        A, diag, diag_np, n, s = self.A, self.diag, self.diag_np, self.n, self.s
        f = lambda y: self.primal(0.0, y, params_)
        ks, Ys = [], []
        for i in range(s):
            pred = y_n
            for j in range(i):
                pred = pred + dt * A[i, j] * ks[j]
            Yi = pred
            if diag_np[i] != 0.0:
                gi = diag[i]

                def newton(Y, _, pred=pred, gi=gi):
                    G = Y - pred - dt * gi * f(Y)
                    J = self.build_jac(f, Y)
                    return Y - jnp.linalg.solve(jnp.eye(n) - dt * gi * J, G), None

                Yi, _ = jax.lax.scan(newton, Yi, None, length=self.newton_iters)
            Ys.append(Yi)
            ks.append(f(Yi))
        return jnp.stack(Ys)  # (s, n)

    def recomputed_step(self, y_prev_k, y_k, params_, dt, lam):
        """One step of the low-memory backward: recompute the stages from the
        pre-step state, then sweep. The post-step state y_k is unused (the
        stages carry the dependence)."""
        return self.sweep(self.stages(y_prev_k, params_, dt), params_, dt, lam)

    def saved_step(self, y_prev_k, y_k, params_, dt, lam, ks):
        """One step of the saved-stage backward: reconstruct the stages from the
        saved dt-scaled stage increments ks (diffrax dense output) as
        Y_i = y_n + sum_j A[i,j]*k_j, with A the full lower-triangular Butcher
        matrix (dt already folded into k) -- exact, no Newton recompute. The
        post-step state y_k is unused."""
        Ys = y_prev_k[None, :] + (self.A @ ks)  # (s, n)
        return self.sweep(Ys, params_, dt, lam)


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
    newton_iters: int = _DEFAULT_NEWTON_ITERS,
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
    the trajectory) and the backward re-solves each step's stages by Newton.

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
        stores only the step states and **recomputes** each step's stage values
        in the backward pass by re-solving the ESDIRK stage equations (a fixed
        ``newton_iters``-iteration Newton scan per implicit stage), so the
        ``(max_steps, s, n)`` dense buffer is never allocated. The recompute is a
        contraction through the same well-conditioned ``I - dt*gamma*J`` the
        forward inverts, so the reconstructed stages -- and the gradient -- match
        the saved-stage path to machine precision; the cost is roughly a second
        per-step stage solve. Use it when the dense-stage buffer is the binding
        memory constraint (a long, large-state plant solve). Guarded to the
        singly-diagonal ESDIRK shape it assumes (explicit first stage, constant
        implicit ``gamma`` -- ``Kvaerno3`` / ``Kvaerno5``); any other tableau
        falls back to the saved-stage path with a :class:`RuntimeWarning`.
    newton_iters : int, optional
        Newton iterations used to recompute each implicit stage when
        ``low_memory=True`` (ignored otherwise). The default converges the
        well-conditioned stage equation to machine precision at the step sizes
        the adaptive forward selects.

    Returns
    -------
    jnp.ndarray
        Final state ``(n,)`` if ``t_eval is None``, else states at ``t_eval``
        ``(len(t_eval), n)``; carries the discrete-adjoint VJP w.r.t. ``y0`` and
        ``params``.
    """
    n0 = y0.shape[0]
    rhs, primal, y0, atol = _prepare_adjoint_problem(
        rhs, y0, t_span, atol, time_dependent=time_dependent, primal_rhs=primal_rhs
    )
    # Build the forward solver from the SHARED single-source-of-truth helper, so
    # it tracks the forward path's per-step configuration (decoupled Newton, a
    # colored root finder, the ESDIRK order) and the two paths cannot drift.
    # ``force_root_finder`` injects explicit root-finder tolerances even into a
    # supplied solver (e.g. the cheaper Kvaerno3), which the step-clipping
    # controller below requires. A ``forward_root_finder`` is the colored
    # ``ColoredVeryChord`` for the *autonomized* forward RHS (the solve here
    # integrates ``[y; tau]`` when ``time_dependent``); its superset pattern is
    # exact and a missed coupling only costs steps (the forward chord
    # self-corrects), so it never affects the result.
    solver = build_implicit_solver(
        rtol,
        atol,
        order=order,
        solver=solver,
        colored_root_finder=forward_root_finder,
        force_root_finder=True,
    )
    A, b, diag_np, s = _esdirk_tableau(solver)
    diag = jnp.asarray(diag_np)
    stages = _EsdirkStages(
        rhs, primal, A, b, diag_np, diag, y0.shape[0], s, jacobian_builder, newton_iters
    )
    use_low_memory = _use_low_memory(low_memory, diag_np)
    step_adjoint = stages.recomputed_step if use_low_memory else stages.saved_step

    out = _discrete_adjoint_solve(
        primal,
        y0,
        params,
        t_span,
        t_eval,
        solver=solver,
        step_adjoint=step_adjoint,
        rtol=rtol,
        atol=atol,
        dt0=dt0,
        max_steps=max_steps,
        save_stages=not use_low_memory,
        factormax=factormax,
    )
    return out[..., :n0] if time_dependent else out
