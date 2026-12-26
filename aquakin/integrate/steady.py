"""Pseudo-transient continuation (PTC) steady-state solver.

The kernels here take a generic flat right-hand side, so they serve both the
plant (:meth:`Plant.steady_state`) and the biofilm reactor
(:meth:`BiofilmReactor.steady_state`); :mod:`aquakin.plant.steady`
re-exports the public names. The plant steady state is the root of the flat right-hand side ``F(y) = dy/dt``.
A plain Newton root-find on ``F(y) = 0`` stalls on stiff plants (long-SRT
digesters, slow biomass) -- far from the solution it overshoots into nonphysical
states or stagnates at local minima of ``||F||``. Forward integration
(:meth:`Plant.run_to_steady_state`) is robust but slow and warm-start dependent.

**Pseudo-transient continuation** bridges the two (Kelley & Keyes 1998). It takes
damped-Newton steps

    (V/dt - J) dy = F(y),    y <- y + dy,    J = dF/dy,

where ``V`` is a positive diagonal scaling. The ``V/dt`` term is a pseudo-time
regularization: at small ``dt`` the step is a stable backward-Euler move along
the physical transient (globally convergent, like time-stepping), and as ``dt``
grows the term vanishes and the step becomes Newton's method (quadratic terminal
convergence). The pseudo-timestep is ramped by Switched-Evolution-Relaxation
(SER), ``dt <- dt * rho_old / rho_new``, where ``rho`` is the mean scaled
residual ``mean_i |F_i| / max(|y_i|, scale_floor)`` and the ratio is clipped to
``[shrink_floor, growth_cap]`` (``dt`` is also capped by ``dt_max``), so ``dt``
grows as the residual falls. After a healthy step (a full step whose ``rho`` did
not rise) ``dt`` grows by at least ``growth_floor``, so a slow residual plateau
does not hold the ramp back. Convergence is tested on the max-norm
``max_i |F_i| / max(|y_i|, scale_floor)``. This is the standard robust method
for "forward integration converges but Newton stalls" systems and the basis of
pseudo-transient flowsheet convergence (Pattison & Baldea 2014).

A **step-acceptance guard** makes the ramp robust to a far-from-solution
overshoot: a step whose scaled residual is non-finite or grows past a generous
factor is rejected (the iterate is held and ``dt`` hard-shrunk toward the stable
backward-Euler limit) rather than accepted. PTC is legitimately non-monotone --
a healthy step can spike the residual and recover -- so the threshold is generous
and a converging run never rejects (it is bit-identical to the unguarded
iteration); only a genuine divergence (which would otherwise run to ``NaN``, e.g.
from a cold start) is pulled back. If a run then goes ``stall_patience``
iterations without a new best residual it restarts from the best iterate at a
smaller ``dt``. The step's positivity limit is applied per state, so one
near-zero concentration cannot shrink the whole step.

``V = diag(max(|y|, floor))`` (per-state pseudo-time) is essential here: plant
states span orders of magnitude (dissolved O2 ~ 2, heterotrophs ~ 2000, gas
fractions ~ 1e-3), and a scalar ``I/dt`` thrashes; the per-state scaling gives
every state a magnitude-consistent pseudo-time and converges smoothly.

The exact Jacobian ``J`` comes from forward-mode AD of the plant RHS. Gradients
of the steady state with respect to parameters (for design sweeps) are obtained
by the implicit function theorem -- differentiating *through* the iteration is
neither possible (a ``while_loop``) nor necessary, since at the root
``F(y*, theta) = 0`` fixes ``dy*/dtheta = -(dF/dy)^{-1} (dF/dtheta)``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from aquakin.core.tolerance import default_atol
from aquakin.integrate.colored_jacobian import StructuredJacobian


@dataclass
class PTCResult:
    """Outcome of a pseudo-transient continuation steady-state solve.

    Attributes
    ----------
    state : jnp.ndarray
        The steady-state vector ``y*`` (root of the RHS), shape
        ``(n_states,)``. Carries the implicit-function-theorem parameter
        gradient (see module docstring), so ``jax.grad`` through a loss on it
        flows to the plant parameters.
    residual : jnp.ndarray
        The final scaled residual ``max_i |F_i| / max(|y_i|, floor)`` (scalar).
    iterations : jnp.ndarray
        Number of PTC iterations taken (scalar int).
    converged : jnp.ndarray
        Whether ``residual <= tol`` was reached within ``max_iter`` (scalar
        bool). Eager callers may ``bool(...)`` it.
    """

    state: jnp.ndarray
    residual: jnp.ndarray
    iterations: jnp.ndarray
    converged: jnp.ndarray


def scaled_resnorm(F: jnp.ndarray, y: jnp.ndarray, floor: float | jnp.ndarray) -> jnp.ndarray:
    """Infinity norm of the *relative* rate ``F / max(|y|, floor)``.

    Scaling by the state magnitude weighs every component comparably -- without
    it the solver only ever sees the large biomass modes and the small soluble
    modes never converge.
    """
    # ``initial=0``: an empty state (a plant of only stateless units) has no
    # residual; the norm is non-negative, so it changes no other result.
    return jnp.max(jnp.abs(F) / jnp.maximum(jnp.abs(y), floor), initial=0.0)


#: The near-zero floor of the default steady-state scaling, as a fraction of the
#: largest warm-start magnitude (see :func:`steady_scale_floor`).
STEADY_FLOOR_FRAC = 1e-6


def steady_scale_floor(y0: ArrayLike) -> jnp.ndarray:
    """The default ``|y|`` floor of the steady-state scaling, from a warm start.

    Each state is scaled by its own warm-start magnitude, floored at
    ``STEADY_FLOOR_FRAC`` times the largest one:
    ``max(|y0_i|, STEADY_FLOOR_FRAC * max_j |y0_j|)``, the near-zero floor the
    integrators' absolute tolerance uses
    (:func:`aquakin.core.tolerance.default_atol`). The floor is in the states'
    own units, so the residual test ``|F_i| / max(|y_i|, floor_i)`` stays
    relative for a model whose concentrations are far below 1 (mol/L), where a
    floor of 1 would make it an absolute test that a warm start already meets.

    Parameters
    ----------
    y0 : array-like
        The warm start (any shape).

    Returns
    -------
    jnp.ndarray
        The per-state floor, shaped like ``y0`` and detached from autodiff.
    """
    return default_atol(y0, atol_factor=1.0, floor_frac=STEADY_FLOOR_FRAC)


def nonneg_mask(nonneg: bool | ArrayLike, n: int) -> jnp.ndarray | None:
    """The states the non-negativity clamp applies to, or ``None`` for none.

    Parameters
    ----------
    nonneg : bool or array-like of bool
        ``True`` clamps every state, ``False`` none; a ``(n,)`` boolean mask
        clamps the states where it is ``True`` (concentrations) and leaves the
        others (a controller's signed integral) free.
    n : int
        The number of states.

    Returns
    -------
    jnp.ndarray or None
        A boolean array broadcastable to ``(n,)``, or ``None`` when no state is
        clamped.

    Raises
    ------
    ValueError
        If a mask does not have shape ``(n,)``.
    """
    if isinstance(nonneg, bool):
        return jnp.asarray(True) if nonneg else None
    mask = jnp.asarray(nonneg, dtype=bool)
    if mask.shape != (n,):
        raise ValueError(
            f"nonneg must be a bool or a ({n},) boolean mask; got shape {tuple(mask.shape)}."
        )
    return mask


def clamp_nonneg(y: jnp.ndarray, mask: jnp.ndarray | None) -> jnp.ndarray:
    """``y`` with the states ``mask`` selects clamped to ``>= 0`` (see :func:`nonneg_mask`)."""
    if mask is None:
        return y
    return jnp.where(mask, jnp.maximum(y, 0.0), y)


def relative_newton_step(
    F: jnp.ndarray, J: jnp.ndarray, solve: Callable, y: jnp.ndarray, floor
) -> jnp.ndarray:
    """The Newton step's size relative to the state, ``max_i |(J^{-1} F)_i| / max(|y_i|, floor_i)``.

    At a root of a regular system the Newton step is the distance to the root,
    a small fraction of the state once the scaled residual is small. Where no
    root is near (a state accumulating at a constant rate, or ``J`` singular
    with ``F`` outside its range) it is large or non-finite; ``inf`` is
    returned for a non-finite step.

    Parameters
    ----------
    F : jnp.ndarray
        The residual at ``y``, shape ``(n,)``.
    J : jnp.ndarray
        Its Jacobian ``dF/dy`` at ``y``, in the form ``solve`` takes.
    solve : callable
        ``solve(J, b) -> J^{-1} b``.
    y : jnp.ndarray
        The state, shape ``(n,)``.
    floor : float or jnp.ndarray
        The scaling floor of :func:`scaled_resnorm`.

    Returns
    -------
    jnp.ndarray
        The scalar relative step.
    """
    step = jnp.max(jnp.abs(solve(J, F)) / jnp.maximum(jnp.abs(y), floor), initial=0.0)
    return jnp.where(jnp.isfinite(step), step, jnp.inf)


def release_held_states(J: jnp.ndarray, F: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """``J`` with every held state's row made an identity row, and the held states.

    A held state has an exactly zero Jacobian row and an exactly zero rate: it
    stays at its start whatever the others do (a heat-balance temperature no
    inflow carries, a biofilm species held fixed), so it is fixed by its start
    value, not by the steady state, and the root is unique given it. Its row then
    says ``dy_i = 0``, so the Newton step and the implicit-function derivative
    leave it where it is rather than dividing by a zero pivot. A state whose row
    is zero but whose rate is not (one drifting at a constant rate) is not held,
    and nor is a conserved quantity (a zero column, as in a tank with no flow):
    both keep their singular ``J``. Bit-identical for a ``J`` with no held state.

    Parameters
    ----------
    J : jnp.ndarray
        The dense Jacobian ``dF/dy``, shape ``(n, n)``.
    F : jnp.ndarray
        The rate at the same state, shape ``(n,)``.

    Returns
    -------
    (J, held) : tuple of jnp.ndarray
        The released Jacobian and the ``(n,)`` boolean mask of held states
        (whose rate is already 0).
    """
    held = jnp.all(J == 0.0, axis=1) & (F == 0.0)
    return jnp.where(held[:, None], jnp.eye(J.shape[0]), J), held


def root_growth_rate(
    J: jnp.ndarray,
    y: jnp.ndarray,
    floor: float | jnp.ndarray,
    start: ArrayLike | None = None,
) -> jnp.ndarray:
    """The largest real part of an eigenvalue of ``dF/dy`` at a root, ignoring absent states.

    A root with an eigenvalue of positive real part is unstable: a perturbation
    along its eigenvector grows, so the dynamics never settle there. The
    washout root of a chemostat (no biomass, substrate at the feed) is one, and
    the pseudo-transient iteration can land on it from a start inside the basin
    of the stable operating point (see :func:`ptc_forward`), so the root's
    stability is part of what ``converged`` reports.

    A state that is numerically zero, ``|y_i| <= eps * floor_i`` (below the
    rounding error of its own scale), at the root **and** at the ``start`` the
    solve began from, is absent: a population that is absent stays absent, and
    the root without it is the steady state the dynamics reach from that start. Its diagonal entry is the rate at which it *would*
    grow if seeded, which says nothing about the stability of the root it is
    absent from, so it is left out (its row and column are replaced by ``-1``
    on the diagonal); every coupling it has to the others is proportional to
    it, so the eigenvalues that remain are those of the states present. The
    pseudo-transient step never takes a positive state exactly to zero (it
    cuts it by at most ``_PTC_FTB_TAU``), so a population that washed out of
    a plant is left at a value such as ``1e-37`` rather than ``0``: from there
    it would take hundreds of days to grow back, longer than any run.

    A state the solve itself drove to zero is not absent: it was present at
    ``start``, so the dynamics from there keep it, and the iteration taking it
    to zero is exactly the washout this test is for (a nitrifier population
    seeded at 1% of its steady value, cut to ``1e-19`` by the pseudo-transient
    step while its growth rate at that root is positive). Without ``start``,
    a state is judged at the root alone.

    Parameters
    ----------
    J : jnp.ndarray
        The dense Jacobian ``dF/dy`` at ``y``, shape ``(n, n)``, before
        :func:`release_held_states` (a released row is an identity row, whose
        eigenvalue ``+1`` is not a growth rate).
    y : jnp.ndarray
        The root, shape ``(n,)``.
    floor : float or jnp.ndarray
        The scaling floor of :func:`scaled_resnorm`, a scalar or ``(n,)``.
    start : array-like, optional
        The state the solve started from, shape ``(n,)``. A state present
        there is kept even when it is numerically zero at the root. ``None``
        (default) judges absence at the root alone.

    Returns
    -------
    jnp.ndarray
        The scalar largest real part, in the inverse time unit of ``dF/dy``;
        ``inf`` when the eigenvalues are not finite. Detached from autodiff.
    """
    # A diagnostic, never differentiated (JAX has no derivative of a
    # non-symmetric eigendecomposition without assumptions it cannot check).
    J, y, floor = jax.lax.stop_gradient((J, y, jnp.asarray(floor)))
    eye = jnp.eye(J.shape[0], dtype=bool)
    zero = jnp.finfo(y.dtype).eps * jnp.broadcast_to(floor, y.shape)
    absent = jnp.abs(y) <= zero
    if start is not None:
        absent = absent & (jnp.abs(jax.lax.stop_gradient(jnp.asarray(start))) <= zero)
    out = absent[:, None] | absent[None, :]
    J = jnp.where(out, jnp.where(eye, -1.0, 0.0), J)
    # An empty Jacobian (a plant of only stateless units) has no mode that
    # grows: the identity is the most negative finite value, so the non-finite
    # guard below still flags only a non-finite eigenvalue.
    growth = jnp.max(jnp.real(jnp.linalg.eigvals(J)), initial=jnp.finfo(y.dtype).min)
    return jnp.where(jnp.isfinite(growth), growth, jnp.inf)


def scaled_residual_event(tol: float, scale_floor):
    """A ``diffrax.Event`` condition: stop once the scaled residual is at most ``tol``.

    The residual is :func:`scaled_resnorm` of the vector field at the current
    state, the quantity :func:`ptc_forward` converges on, so a forward solve
    stopped by this event meets the same test as the algebraic solve.
    """

    def cond_fn(t, y, args, *, terms, solver, **kwargs):
        del kwargs
        F = solver.func(terms, t, y, args)
        return scaled_resnorm(F, y, scale_floor) <= tol

    return cond_fn


# The PTC step's fixed factors (see :func:`_ptc_step`).
_PTC_REJECT_SHRINK = 0.1  # dt multiplier on a rejected step (toward stability)
_PTC_DT_MIN = 1e-12  # floor so a rejected dt cannot underflow to zero
_PTC_FTB_TAU = 0.95  # fraction-to-boundary safety factor (item 1)
_PTC_LS_BETA = 0.5  # backtracking step factor (item 2)
_PTC_LS_MAX = 20  # max backtracks (alpha shrinks to ~1e-6)
_PTC_HEALTHY_RISE = 1.05  # a full step whose SER residual rose <= 5% is healthy
_PTC_STALL_SHRINK = 0.1  # dt multiplier on a stall restart (item 3)
#: The pseudo-time term of a state is kept at least this many times its
#: Jacobian diagonal where that is positive (a growing population), so the
#: step's diagonal stays positive and the step follows the growth instead of
#: reversing it (see :func:`_ptc_step`).
_PTC_GROWTH_GUARD = 2.0

#: Largest relative Newton step ``max_i |(J^{-1} F)_i| / max(|y_i|, floor_i)``
#: at which an iterate whose scaled residual meets ``tol`` is reported as a
#: steady state (see :func:`relative_newton_step`). The residual is relative to
#: ``|y|``, so on its own it is met by a state that grows until its constant
#: rate is small beside it (``dy/dt = 2`` "converges" at ``y = 2e6``); the
#: Newton step there is unbounded, while at a root it is the distance to the
#: root, a small fraction of the state. ``1`` only refuses an iterate whose
#: linearization puts the root at least its own size away.
ROOT_STEP_MAX = 1.0
STEP_TOL = 10.0

#: Raised when a steady state is differentiated where ``dF/dy`` is singular.
SINGULAR_STEADY_MESSAGE = (
    "The steady state's Jacobian dF/dy is singular, so the steady state is not "
    "unique (a conserved quantity, such as a tank with no flow through it) and "
    "its implicit-function derivative does not exist."
)


@dataclass(frozen=True)
class _PTCSettings:
    """What one :func:`_ptc_step` reads: the residual ``F(y)``, its Jacobian, the
    solve of the step matrix, the identity, the SER residual norm and
    :func:`ptc_forward`'s step options."""

    F: Callable
    jac: Callable
    solve: Callable
    ser_resnorm: Callable
    eye: jnp.ndarray
    scale_floor: float | jnp.ndarray
    nonneg: jnp.ndarray | None
    divergence_factor: float
    shrink_floor: float
    growth_cap: float
    growth_floor: float
    dt_max: float
    stall_patience: int


def _ptc_step(carry, cfg: _PTCSettings):
    """One globalized pseudo-transient continuation step of :func:`ptc_forward`.

    A bare backward-Euler step at a large
    pseudo-time can overshoot -- through zero into the post-solve clip, or far
    past the trajectory -- and, with no control on the residual, wander or
    compound to a non-physical value that never recovers within ``max_iter``.
    Three safeguards prevent this:
     (1) a per-state positivity limit (fraction-to-boundary): each component that
         would cross zero has its own update cut to ``_PTC_FTB_TAU`` of its distance to
         zero. It is per state, not a common step length: a common length is set
         by the single state nearest zero, and a near-zero state that the Newton
         step drives negative (nitrate in an anoxic tank) then shrinks the whole
         step ~20x per iteration until it stalls the solve (issue #627);
     (2) a backtracking line search that shrinks the step until its residual is
         within ``divergence_factor`` of the BEST residual seen so far. Gating
         against the best (not the current) residual is what forbids the runaway:
         a permissive bound on the *current* residual lets each accepted spike
         raise the ceiling for the next, ratcheting up without limit, whereas the
         best residual only decreases, so the bound only tightens -- while still
         admitting PTC's benign transient spikes that a strictly monotone line
         search would suppress (and which the pseudo-time ramp relies on). This is
         deliberately PERMISSIVE (a wide ``divergence_factor``): the cheap
         algebraic fallbacks downstream -- parameter continuation and pseudo-
         arclength (:func:`continuation_solve`, :func:`arclength_continuation_solve`)
         -- recover the out-of-basin / near-fold cases far faster than the
         time-integration backstop, so the right design is a wide-basin PTC that
         converges most cases quickly and hands the rest to those fallbacks; and
     (3) a stall restart: a permissive step can still leave the basin, so after
         ``stall_patience`` iterations without a new best residual the iterate is
         reset to the best one with a smaller ``dt``.
    On a step that cannot be brought within the bound, the iterate is held and dt
    hard-shrunk for a stabler retry.

    The pseudo-time term ``s_i / dt`` of a growing state is also held at least
    ``_PTC_GROWTH_GUARD`` times its positive Jacobian diagonal ``J_ii`` (its
    growth rate). ``s_i / dt`` carries the state's unit while ``J_ii`` does
    not, so a small state, or the same state in a larger unit (kg/m3 rather
    than g/m3), gives a term below ``J_ii``: the step's diagonal turns
    negative, the backward-Euler step reverses the growth, and the iteration
    lands on the unstable root where the population is gone (a chemostat's
    washout). With the guard the diagonal stays at least ``J_ii``, so a step
    at most doubles the state along its growth. Where every ``J_ii`` is
    negative, as at a stable root fed with the population, it changes nothing.

    Parameters
    ----------
    carry : tuple
        ``(y, dt, r, rs, r_best, y_best, rs_best, dt_best, rs_low, since, k)``:
        the iterate, its pseudo-time step, its max- and SER-norm residuals, the
        best iterate so far with its residuals and step, the lowest SER residual
        seen, the iterations since progress, and the iteration count.
    cfg : _PTCSettings

    Returns
    -------
    tuple
        The next ``carry``.
    """
    y, dt, r, rs, r_best, y_best, rs_best, dt_best, rs_low, since, k = carry
    Fy = cfg.F(y)
    J = cfg.jac(y)
    s = jnp.maximum(jnp.abs(y), cfg.scale_floor)
    # (V/dt - J) dy = F, with V = diag(s): backward-Euler pseudo-time step,
    # each state's term held at least _PTC_GROWTH_GUARD times its own positive
    # growth rate J_ii (see the guard in the docstring).
    pseudo = jnp.maximum(s / dt, _PTC_GROWTH_GUARD * jnp.diagonal(J))
    A = cfg.eye * pseudo[:, None] - J
    dy = cfg.solve(A, Fy)

    # (1) Per-state positivity limit: a currently-positive state may fall by at
    # most ``_PTC_FTB_TAU`` of its value; other components keep their full update.
    if cfg.nonneg is not None:
        dy = jnp.where(cfg.nonneg & (dy < 0.0) & (y > 0.0), jnp.maximum(dy, -_PTC_FTB_TAU * y), dy)

    def _trial(alpha):
        yt = clamp_nonneg(y + alpha * dy, cfg.nonneg)  # clip roundoff negatives
        Ft = cfg.F(yt)
        return yt, scaled_resnorm(Ft, yt, cfg.scale_floor), cfg.ser_resnorm(Ft, yt)

    # (2) Backtrack while the step overshoots beyond divergence_factor x the
    # best residual so far (non-monotone bound). A converging step accepts the
    # full step with no backtrack.
    bound = cfg.divergence_factor * r_best
    yt0, rt0, rst0 = _trial(jnp.asarray(1.0))

    def _ls_cond(c):
        _, _, rt, _, j = c
        return (~(jnp.isfinite(rt) & (rt <= bound))) & (j < _PTC_LS_MAX)

    def _ls_body(c):
        alpha, _, _, _, j = c
        a = alpha * _PTC_LS_BETA
        yt, rt, rst = _trial(a)
        return (a, yt, rt, rst, j + 1)

    _, y_trial, r_trial, rs_trial, n_back = jax.lax.while_loop(
        _ls_cond, _ls_body, (jnp.asarray(1.0), yt0, rt0, rst0, jnp.asarray(0))
    )

    # Accept a step within the bound; otherwise hold the iterate and hard-shrink
    # dt for a stabler retry (the net for a direction the line search could not
    # bring within the bound).
    accept = jnp.isfinite(r_trial) & (r_trial <= bound)
    y_new = jnp.where(accept, y_trial, y)
    r_new = jnp.where(accept, r_trial, r)
    rs_new = jnp.where(accept, rs_trial, rs)
    # Accept: Switched-Evolution-Relaxation grows dt inversely to the residual
    # ratio (capped above, floored below), and at least by ``growth_floor`` after
    # a healthy step. Reject: hard-shrink dt toward the stable limit (floored so
    # it cannot underflow to zero).
    ser = jnp.clip(rs / jnp.maximum(rs_trial, 1e-30), cfg.shrink_floor, cfg.growth_cap)
    healthy = (n_back == 0) & (rs_trial <= _PTC_HEALTHY_RISE * rs)
    ser = jnp.where(healthy, jnp.maximum(ser, cfg.growth_floor), ser)
    dt_new = jnp.where(
        accept, jnp.minimum(cfg.dt_max, dt * ser), jnp.maximum(dt * _PTC_REJECT_SHRINK, _PTC_DT_MIN)
    )

    # (3) Track the best iterate; restart from it after a stall. Progress is a
    # new best on either norm: the max-norm can sit on one slow state for many
    # iterations while the mean (what SER steers by) is still falling, and a
    # restart there would throw that progress away.
    improved = r_new < r_best
    progress = improved | (rs_new < rs_low)
    rs_low = jnp.minimum(rs_low, rs_new)
    r_best = jnp.where(improved, r_new, r_best)
    y_best = jnp.where(improved, y_new, y_best)
    rs_best = jnp.where(improved, rs_new, rs_best)
    dt_best = jnp.where(improved, dt_new, dt_best)
    since = jnp.where(progress, 0, since + 1)
    restart = (cfg.stall_patience > 0) & (since >= cfg.stall_patience)
    dt_best = jnp.where(restart, jnp.maximum(dt_best * _PTC_STALL_SHRINK, _PTC_DT_MIN), dt_best)
    y_new = jnp.where(restart, y_best, y_new)
    r_new = jnp.where(restart, r_best, r_new)
    rs_new = jnp.where(restart, rs_best, rs_new)
    dt_new = jnp.where(restart, dt_best, dt_new)
    since = jnp.where(restart, 0, since)
    return (
        y_new,
        dt_new,
        r_new,
        rs_new,
        r_best,
        y_best,
        rs_best,
        dt_best,
        rs_low,
        since,
        k + 1,
    )


def ptc_forward(
    rhs: Callable[[jnp.ndarray, Any], jnp.ndarray],
    params: Any,
    y0: jnp.ndarray,
    *,
    dt0: float = 1e-2,
    dt_max: float = 1e10,
    growth_cap: float = 10.0,
    shrink_floor: float = 0.2,
    max_iter: int = 400,
    tol: float = 1e-6,
    scale_floor: float | jnp.ndarray | None = None,
    nonneg: bool | ArrayLike = True,
    divergence_factor: float = 1000.0,
    growth_floor: float = 2.0,
    ser_norm: str = "mean",
    stall_patience: int = 30,
    jac_fn: Callable | None = None,
    day: float = 1.0,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Run the PTC iteration to a steady state of ``rhs(y, params) = 0``.

    Pure forward solve (no gradient). Implemented as a ``jax.lax.while_loop`` so
    it is jit-compatible; differentiate via :func:`solve_steady_state`, which
    attaches the implicit-function-theorem gradient.

    Parameters
    ----------
    rhs : callable
        ``rhs(y, params) -> dydt`` -- the flat plant right-hand side at a fixed
        (constant) influent.
    params : pytree
        The parameters passed to ``rhs``: a vector, or any pytree of arrays.
    y0 : jnp.ndarray
        Initial guess / warm start, shape ``(n_states,)``.
    dt0 : float
        Initial pseudo-timestep. Small is safe (the iteration starts as stable
        time-stepping); the SER ramp grows it automatically.
    dt_max : float
        Cap on the pseudo-timestep (the near-Newton regime).
    growth_cap : float
        Maximum per-step growth factor of the SER ramp (SER is otherwise
        aggressive). ~10 converges the BSM plants smoothly.
    shrink_floor : float
        Minimum per-step factor (a residual increase shrinks ``dt`` toward a
        more stable step), bounded below by this.
    max_iter : int
        Iteration cap.
    tol : float
        Convergence tolerance on the scaled residual.
    scale_floor : float or array-like, optional
        Lower bound on ``|y|`` in the per-state scaling (the ``V`` diagonal and
        the residual scaling), so near-zero states do not blow up the scale.
        A scalar, or one value per state. ``None`` (default) takes
        :func:`steady_scale_floor` of ``y0``, which keeps the residual test
        relative in any concentration unit; a floor of ``1`` makes it absolute,
        so a state near ``1e-6`` would meet it at the start.
    nonneg : bool or array-like of bool
        Clamp the state to ``>= 0`` after each step (concentrations are
        non-negative): ``True`` clamps every state, a ``(n_states,)`` boolean
        mask only the states where it is ``True``, so a signed state (a
        controller's integral) can reach a negative root. A bool is static.
    divergence_factor : float
        Step-acceptance guard threshold. A step is rejected (the iterate is held
        and ``dt`` hard-shrunk) when the scaled residual is non-finite or grows by
        more than this factor in one step -- catching a far-from-solution Newton
        overshoot that would otherwise run to ``NaN`` (a cold-start divergence).
        PTC is legitimately non-monotone (a healthy step can spike the residual
        ~30x and recover), so the default ``1000`` is deliberately generous: it
        sits in the wide gap between benign and catastrophic growth, so a
        converging run never rejects (it is bit-identical to no guard) while a
        diverging one is pulled back. Set to ``inf`` to reject only non-finite
        steps.
    growth_floor : float
        Minimum per-step growth of ``dt`` after a *healthy* step: a full step
        (no backtrack) whose SER residual did not rise by more than 5%. SER alone
        grows ``dt`` only as fast as the residual falls, so on a slow plateau (a
        settler sludge blanket filling) it crawls for hundreds of iterations at a
        tiny ``dt`` although every step is clean. ``1.0`` disables it (pure SER).
    ser_norm : {"mean", "max"}
        The residual norm the SER ratio is taken on. ``"mean"`` (default) uses the
        mean of ``|F_i| / max(|y_i|, scale_floor)``; ``"max"`` uses the scaled
        max-norm (the convergence measure). The max-norm jumps between states as
        the worst component changes, so a ratio of successive max-norms is a noisy
        progress signal; the mean reflects the whole state. Convergence is always
        tested on the max-norm. Static.
    stall_patience : int
        If neither the max-norm nor the SER residual has reached a new best for
        this many iterations, restart from the best iterate with ``dt`` cut to a tenth of
        its value there (each further restart cuts again). This recovers a run
        that a permissive non-monotone step (see ``divergence_factor``) has
        thrown out of the basin, rather than letting it wander to ``max_iter``.
        ``0`` disables it.
    jac_fn : callable, optional
        Custom Jacobian materializer ``(F, y) -> dF/dy``, used in place of the
        default dense ``jax.jacfwd(F)`` at each iteration. The PTC step
        ``(V/dt - J) dy = F`` is unchanged, so the result is identical whenever
        ``jac_fn`` returns the true Jacobian (e.g. a column-compressed colored-AD
        materializer, which equals the dense Jacobian on its sparsity-pattern
        support but forms it in far fewer Jacobian-vector products). ``None``
        (default) uses dense ``jax.jacfwd``. A
        :class:`~aquakin.integrate.colored_jacobian.StructuredJacobian` also
        solves the step with the linear solver its pattern calls for (the
        block-tridiagonal LU for a banded one) instead of a dense
        ``jnp.linalg.solve``.

    Returns
    -------
    (state, residual, iterations, converged)
        All ``jnp`` scalars/arrays (trace-safe). ``converged`` needs the
        residual at most ``tol`` **and** a Newton step from the returned state
        of at most ``ROOT_STEP_MAX`` times its size
        (:func:`relative_newton_step`): the scaled residual alone is met by a
        state that grows without bound, and by any point of a continuum of
        roots where ``dF/dy`` is singular (a conserved quantity). It also
        needs a stable root: no eigenvalue of ``dF/dy`` with a real part
        above ``tol`` (:func:`root_growth_rate`), since the dynamics never
        settle on an unstable one (a chemostat's washout).
    """
    n = y0.shape[0]
    mask = nonneg_mask(nonneg, n)
    eye = jnp.eye(n)
    if scale_floor is None:
        scale_floor = steady_scale_floor(y0)

    def F(y):
        return rhs(y, params)

    jac = jax.jacfwd(F) if jac_fn is None else (lambda y: jac_fn(F, y))
    solve = jac_fn.solve if isinstance(jac_fn, StructuredJacobian) else jnp.linalg.solve

    if ser_norm not in ("mean", "max"):
        raise ValueError(f"ser_norm must be 'mean' or 'max'; got {ser_norm!r}.")

    def _ser_resnorm(Fv, yv):
        if ser_norm == "max":
            return scaled_resnorm(Fv, yv, scale_floor)
        return jnp.mean(jnp.abs(Fv) / jnp.maximum(jnp.abs(yv), scale_floor))

    cfg = _PTCSettings(
        F=F,
        jac=jac,
        solve=solve,
        ser_resnorm=_ser_resnorm,
        eye=eye,
        scale_floor=scale_floor,
        nonneg=mask,
        divergence_factor=divergence_factor,
        shrink_floor=shrink_floor,
        growth_cap=growth_cap,
        growth_floor=growth_floor,
        dt_max=dt_max,
        stall_patience=stall_patience,
    )

    def distance(y):
        Fv, J = F(y), jac(y)
        if not isinstance(jac_fn, StructuredJacobian):
            J, _ = release_held_states(J, Fv)
        return relative_newton_step(Fv, J, solve, y, scale_floor)

    def far(y, r):
        return jax.lax.cond(r <= tol, distance, lambda y: jnp.asarray(jnp.inf, y.dtype), y)

    def step(carry):
        inner = _ptc_step(carry[0], cfg)
        return inner, far(inner[0], inner[2])

    def cond(carry):
        inner, d = carry
        # A non-finite distance at a small residual is a singular dF/dy: no
        # further step makes that root unique, so stop there (not converged).
        r = inner[2]
        go = (r > tol) | (jnp.isfinite(d) & (d > STEP_TOL * tol))
        return go & (inner[-1] < max_iter)

    F0 = F(y0)
    r0 = scaled_resnorm(F0, y0, scale_floor)
    rs0 = _ser_resnorm(F0, y0)
    dt_init = jnp.asarray(dt0)
    init = (y0, dt_init, r0, rs0, r0, y0, rs0, dt_init, rs0, jnp.asarray(0), jnp.asarray(0))
    (y_star, _, r_star, *_, k_star), _ = jax.lax.while_loop(cond, step, (init, far(y0, r0)))
    F_star, J_star = F(y_star), jac(y_star)
    growth = root_growth_rate(J_star, y_star, scale_floor, start=y0)
    if not isinstance(jac_fn, StructuredJacobian):
        J_star, _ = release_held_states(J_star, F_star)
    newton = relative_newton_step(F_star, J_star, solve, y_star, scale_floor)
    converged = (r_star <= tol) & (newton <= STEP_TOL * tol) & (growth * day <= tol)
    return y_star, r_star, k_star, converged


def solve_steady_state(
    rhs: Callable[[jnp.ndarray, Any], jnp.ndarray],
    params: Any,
    y0: jnp.ndarray,
    *,
    jac_fn: Callable | None = None,
    primal_rhs: Callable | None = None,
    **ptc_kwargs,
) -> PTCResult:
    """PTC steady-state solve with implicit-function-theorem parameter gradients.

    Runs :func:`ptc_forward` (its iteration is gradient-blocked), then re-attaches
    the parameter gradient analytically: at the root ``F(y*, params) = 0`` the
    implicit function theorem gives ``dy*/dparams = -(dF/dy)^{-1}(dF/dparams)``,
    so a reverse-mode cotangent ``g`` on the state maps to the parameter gradient
    ``-(dF/dparams)^T (dF/dy)^{-T} g`` -- one transposed Jacobian solve plus one
    vector-Jacobian product, no differentiation through the iteration.

    .. note::
       The gradient assumes a **full-rank** steady Jacobian ``dF/dy`` at the
       root -- the case for every shipped model at its operating point, where
       the transposed solve is exact. If the Jacobian is rank-deficient (a fully
       dormant/depleted species gives a zero row, so the root is not locally
       unique along that null direction), the true IFT cotangent is undefined.
       The backward still uses the plain dense solve (no least-squares
       fallback; see :func:`_ift_state`), so its result there may be non-finite
       or arbitrary, and a gradient w.r.t. a parameter that moves only a dormant
       species is not reliable. The forward iteration is unaffected -- its
       pseudo-time term keeps the per-step operator non-singular regardless.

    Parameters
    ----------
    rhs : callable
        ``rhs(y, params) -> dydt``.
    params : pytree
        The parameters passed to ``rhs`` (the differentiable input): a vector,
        or any pytree of arrays.
    y0 : jnp.ndarray
        Warm start.
    jac_fn : callable, optional
        Custom Jacobian materializer ``(F, y) -> dF/dy`` for the PTC iteration
        (e.g. a colored-AD column-compression builder); see :func:`ptc_forward`.
        A plain callable accelerates only the iteration Jacobian; the one-shot
        implicit-function-theorem gradient Jacobian below stays dense (a single
        evaluation, negligible against the ~tens of iteration Jacobians). A
        :class:`~aquakin.integrate.colored_jacobian.StructuredJacobian`, exact
        at every state, is used for that gradient too.
    primal_rhs : callable, optional
        Alternate ``rhs(y, params)`` for the **forward iteration only** -- e.g.
        one closing over a precomputed (cached) recycle map, which is identical to
        the probed map but cheaper and free of the per-call probing that leaks a
        traced intermediate under ``jit``. The **gradient** (the
        implicit-function-theorem backward) uses the map-*recomputing* ``rhs`` so
        a parameter the recycle map depends on (a flow setpoint) keeps its
        ``d(map)/d(param)`` term. ``None`` (default) uses ``rhs`` for both.
    **ptc_kwargs
        Forwarded to :func:`ptc_forward` (``dt0``, ``growth_cap``, ``tol``, ...).

    Returns
    -------
    PTCResult
        ``state`` carries the IFT gradient w.r.t. ``params``.
    """
    y_star, residual, iterations, converged = ptc_forward(
        rhs if primal_rhs is None else primal_rhs, params, y0, jac_fn=jac_fn, **ptc_kwargs
    )
    # The iteration is not reverse-differentiable (a while_loop); block any
    # attempt to differentiate through it and re-inject the exact parameter
    # gradient via the implicit function theorem below.
    y_star = jax.lax.stop_gradient(y_star)
    state = _ift_state(rhs, jac_fn, y_star, params)
    return PTCResult(state=state, residual=residual, iterations=iterations, converged=converged)


@dataclass
class ContinuationResult:
    """Outcome of a natural-parameter continuation steady-state solve.

    Attributes
    ----------
    state : jnp.ndarray
        Steady state at ``params_target`` (carries the implicit-function-theorem
        parameter gradient, like :func:`solve_steady_state`).
    residual : jnp.ndarray
        Final corrector scaled residual.
    converged : jnp.ndarray
        Whether the path reached ``params_target`` (arc ``s = 1``) with every
        corrector converged.
    continuation_steps : int
        Number of accepted parameter steps taken along the path.
    corrector_iterations : int
        Total PTC iterations summed over every corrector solve.
    """

    state: jnp.ndarray
    residual: jnp.ndarray
    converged: jnp.ndarray
    continuation_steps: int
    corrector_iterations: int


def make_continuation_kernels(rhs, jac_fn=None, ptc_kwargs=None):
    """Build the jitted predictor / corrector for :func:`continuation_solve`.

    The plant ``rhs`` is captured, so the pair compiles once; pass them back via
    ``kernels=`` so a sweep over many target parameter sets (e.g. a sensitivity
    screen) reuses one compilation instead of recompiling per target. The
    predictor and corrector take the parameters as arguments, so a single
    compilation serves every target.
    """
    ptc_kwargs = dict(ptc_kwargs or {})

    @jax.jit
    def predict(params_known, dtheta, y, s, ds):
        # Euler tangent predictor along the path params(s) = params_known + s*dtheta:
        # dy/ds = -(dF/dy)^{-1} (dF/dparams) dparams, extrapolated by one step ds.
        params_s = params_known + s * dtheta
        J = jax.jacfwd(lambda yy: rhs(yy, params_s))(y)
        _, dFds = jax.jvp(lambda th: rhs(y, th), (params_s,), (dtheta,))
        t = jnp.linalg.solve(J, -dFds)
        y_pred = y + ds * t
        # Zeroth-order fallback (hold y) if the tangent is non-finite -- a
        # near-singular dF/dy near a fold, where a small ds and the corrector
        # recover (pseudo-arclength is the rigorous fold treatment, a later step).
        return jnp.where(jnp.all(jnp.isfinite(y_pred)), y_pred, y)

    @jax.jit
    def correct(params_next, y_pred):
        return ptc_forward(rhs, params_next, y_pred, jac_fn=jac_fn, **ptc_kwargs)

    return predict, correct


def continuation_solve(
    rhs,
    params_known,
    y_known,
    params_target,
    *,
    kernels=None,
    jac_fn=None,
    ds0: float = 0.25,
    ds_min: float = 1.0e-3,
    ds_grow: float = 1.7,
    ds_shrink: float = 0.5,
    max_continuation_steps: int = 200,
    **ptc_kwargs,
) -> ContinuationResult:
    """Reach a far steady state by natural-parameter predictor-corrector continuation.

    A direct PTC solve from a warm start fails when the start is outside the basin
    of the target steady state -- the case for a parameter set far from the one the
    warm start was built for. Continuation reaches it by *deforming* from a known
    solution: it steps the parameters along the segment
    ``params(s) = params_known + s (params_target - params_known)``, ``s: 0 -> 1``,
    and at each point an Euler (tangent) predictor supplies the next initial guess
    and :func:`ptc_forward` (the permissive r_best-bounded corrector) refines it. The
    step ``ds`` is adaptive -- it grows on easy convergence and shrinks (the iterate
    held) on a corrector failure -- so every corrector starts inside the basin of
    the branch continuously connected to ``(params_known, y_known)``. This both
    reaches states a cold solve cannot and tracks the *physical* branch (the one
    connected to the known operating point) rather than whatever root a far solve
    lands in (Allgower & Georg, Numerical Continuation Methods).

    Parameters
    ----------
    rhs : callable
        ``rhs(y, params) -> dydt``.
    params_known, y_known : jnp.ndarray
        A known steady state: ``rhs(y_known, params_known) ~ 0``.
    params_target : jnp.ndarray
        The parameter set whose steady state is wanted.
    kernels : tuple, optional
        Pre-built ``(predict, correct)`` from :func:`make_continuation_kernels`,
        to avoid recompiling per target in a sweep. Built internally if ``None``.
    ds0, ds_min, ds_grow, ds_shrink, max_continuation_steps : float / int
        Adaptive continuation-step controls.
    **ptc_kwargs
        Forwarded to the :func:`ptc_forward` corrector. Without a
        ``scale_floor`` (or with ``None``) every corrector takes
        :func:`steady_scale_floor` of ``y_known``.

    Returns
    -------
    ContinuationResult
    """
    if kernels is None:
        if ptc_kwargs.get("scale_floor") is None:
            # One floor for every corrector, from the known state's scale.
            ptc_kwargs["scale_floor"] = steady_scale_floor(y_known)
        predict, correct = make_continuation_kernels(rhs, jac_fn, ptc_kwargs)
    else:
        predict, correct = kernels
    dtheta = params_target - params_known
    y = jax.lax.stop_gradient(y_known)
    s = 0.0
    ds = float(ds0)
    total_iters = 0
    accepted = 0
    residual = jnp.asarray(jnp.inf)
    for _ in range(int(max_continuation_steps)):
        if s >= 1.0 - 1.0e-9:
            break
        ds = min(ds, 1.0 - s)
        y_pred = predict(params_known, dtheta, y, jnp.asarray(s), jnp.asarray(ds))
        params_next = params_known + (s + ds) * dtheta
        y_new, res, iters, conv = correct(params_next, y_pred)
        total_iters += int(iters)
        if bool(conv):
            y = y_new
            s = s + ds
            residual = res
            ds = min(ds * ds_grow, 1.0)
            accepted += 1
        else:
            ds = ds * ds_shrink
            if ds < ds_min:
                break
    converged = bool(s >= 1.0 - 1.0e-9)
    y_star = jax.lax.stop_gradient(y)
    state = _ift_state(rhs, jac_fn, y_star, params_target)
    return ContinuationResult(
        state=state,
        residual=residual,
        converged=jnp.asarray(converged),
        continuation_steps=accepted,
        corrector_iterations=total_iters,
    )


@dataclass
class ArclengthResult:
    """Outcome of a pseudo-arclength continuation steady-state solve.

    Attributes
    ----------
    state : jnp.ndarray
        The operating point at ``params_target`` when ``status == "converged"``;
        otherwise the last point reached on the branch (the fold, for
        ``"past_fold"``). Carries the implicit-function-theorem parameter gradient.
    residual : jnp.ndarray
        Final scaled residual.
    status : str
        ``"converged"`` -- the operating branch reached ``params_target``, so the
        operating point exists (and is returned). ``"past_fold"`` -- the branch
        turned back at a fold (saddle-node bifurcation) *before* the target, so no
        operating-branch steady state exists there: the parameters are past the
        survival limit and the only steady state is on another branch (e.g.
        washout). ``"failed"`` -- the continuation could not advance (inconclusive).
    s_max : float
        Furthest continuation parameter reached. For ``"past_fold"`` this is the
        fold location: the operating branch exists only for ``s <= s_max < 1``.
    continuation_steps, corrector_iterations : int
        Work counters.
    """

    state: jnp.ndarray
    residual: jnp.ndarray
    status: str
    s_max: float
    continuation_steps: int
    corrector_iterations: int
    branch: tuple | None = None
    """When ``record_branch=True``, the traced branch as ``(s, ys)``: ``s`` shape
    ``(n_pts,)`` is the continuation parameter (``params_known + s*dtheta``) and
    ``ys`` shape ``(n_pts, n_state)`` the corresponding states, in trace order.
    With recording on, the trace continues **past** a fold onto the unstable arm
    (so a full saddle-node S-curve is captured), while ``status``/``s_max`` still
    report the fold. ``None`` when recording is off (the default)."""

    @property
    def converged(self):
        return jnp.asarray(self.status == "converged")


def make_arclength_kernels(rhs, scale, ptc_kwargs=None):
    """Build the jitted scaled-pseudo-arclength corrector / tangent kernels.

    Works in the scaled state ``z = y / scale`` so the large (biomass) and tiny
    (gas) states contribute comparably to the arclength -- otherwise the arclength
    is swamped by the large states and the continuation parameter ``s`` barely
    advances. The augmented operator ``A = [[F_z, F_s], [t^T]]`` with
    ``F_z = (dF/dy) diag(scale)`` is non-singular even where ``dF/dy`` is singular
    (the fold / soft direction), so the corrector converges to machine precision
    where a plain Newton/PTC step overshoots. The tangent (the predictor and the
    fold detector) is the free AD direction. Captures ``rhs`` and ``scale``, so it
    compiles once; reuse across targets via ``kernels=``. The corrector's residual
    floor is ``ptc_kwargs["scale_floor"]``, or :func:`steady_scale_floor` of
    ``scale`` when it is absent or ``None``.
    """
    ptc_kwargs = dict(ptc_kwargs or {})
    floor = ptc_kwargs.get("scale_floor")
    if floor is None:
        floor = steady_scale_floor(scale)
    n = int(scale.shape[0])

    @jax.jit
    def corrector(z, s, pk, dtheta, uz, us, tz, ts, dsig):
        y = scale * z
        ps = pk + s * dtheta
        F = rhs(y, ps)
        Fz = jax.jacfwd(lambda yy: rhs(yy, ps))(y) * scale[None, :]
        _, Fs = jax.jvp(lambda th: rhs(y, th), (ps,), (dtheta,))
        N = tz @ (z - uz) + ts * (s - us) - dsig
        A = jnp.zeros((n + 1, n + 1))
        A = A.at[:n, :n].set(Fz).at[:n, n].set(Fs).at[n, :n].set(tz).at[n, n].set(ts)
        du = jnp.linalg.solve(A, -jnp.concatenate([F, jnp.asarray([N])]))
        return z + du[:n], s + du[n], scaled_resnorm(F, y, floor), A

    @jax.jit
    def tangent(A, tz, ts):
        t = jnp.linalg.solve(A, jnp.zeros(n + 1).at[n].set(1.0))
        t = t / jnp.linalg.norm(t)
        t = jnp.where((t[:n] @ tz + t[n] * ts) < 0.0, -t, t)
        return t[:n], t[n]

    @jax.jit
    def init_tangent(z0, pk, dtheta):
        y = scale * z0
        Fz = jax.jacfwd(lambda yy: rhs(yy, pk))(y) * scale[None, :]
        _, Fs = jax.jvp(lambda th: rhs(y, th), (pk,), (dtheta,))
        t = jnp.concatenate([jnp.linalg.solve(Fz, -Fs), jnp.asarray([1.0])])
        t = t / jnp.linalg.norm(t)
        return t[:n], t[n]

    return corrector, tangent, init_tangent


class _BranchRecorder:
    """Optional ``(s, y)`` trace of an arclength continuation branch.

    When disabled every method is a cheap no-op and :meth:`result` is ``None``.
    When enabled it accumulates the accepted ``(s, y)`` points (seeded with the
    known start) so a full saddle-node S-curve -- including the unstable arm past
    a fold -- can be returned, while the solve's ``status`` / ``s_max`` still
    report the fold. Isolated from the continuation hot loop so the loop body
    reads as the continuation algorithm rather than the recording bookkeeping.
    """

    def __init__(self, enabled, y_known):
        self.enabled = bool(enabled)
        self._s: list[float] = [0.0] if self.enabled else []
        self._y: list[jnp.ndarray] = [jnp.asarray(y_known)] if self.enabled else []

    def record(self, s, y):
        """Append an accepted continuation point (a no-op when disabled)."""
        if self.enabled:
            self._s.append(float(s))
            self._y.append(y)

    def result(self):
        """The traced branch as ``(s, ys)`` arrays, or ``None`` when disabled."""
        if not self.enabled:
            return None
        return (jnp.asarray(self._s), jnp.stack([jnp.asarray(v) for v in self._y]))


def arclength_continuation_solve(
    rhs,
    params_known,
    y_known,
    params_target,
    *,
    kernels=None,
    scale=None,
    ptc_kwargs=None,
    dsigma0=0.05,
    dsigma_min=1.0e-5,
    dsigma_max=2.0,
    ds_grow=1.6,
    ds_shrink=0.5,
    max_steps=1500,
    corrector_iters=15,
    tol=1.0e-6,
    nonneg=True,
    s_tol=1.0e-4,
    fold_margin=2.0e-2,
    max_correction=0.5,
    record_branch=False,
):
    """Reach a far operating point by scaled pseudo-arclength continuation.

    Tracks the steady-state branch ``F(y, s) = rhs(y, params_known + s*dtheta) = 0``
    from the known solution (``s=0``) toward ``params_target`` (``s=1``) by
    arclength, with the fold-regularizing augmented corrector
    (:func:`make_arclength_kernels`). It does two things a direct solve and
    natural-parameter continuation cannot: it reaches operating points behind a
    near-singular ``dF/dy`` (the augmented operator does not invert it), and it
    **detects when the operating branch folds before the target** -- a saddle-node
    bifurcation past which no operating-branch steady state exists (the system can
    only be on another branch, e.g. washout). The ``status`` of the result is the
    physical operating-regime criterion: ``"converged"`` (the operating point
    exists, returned) vs ``"past_fold"`` (it does not -- the sample is outside the
    viable regime). (Allgower & Georg; Keller pseudo-arclength.)

    A converged corrector step is accepted only if it lands within
    ``max_correction * dsigma`` of its predictor (distance in the scaled
    ``(z, s)`` space). Near a fold the step's hyperplane can also cut another
    branch, and a corrector that converges there would carry the trace onto it
    without the tangent ever reversing, so the fold would go undetected and
    another branch's state would be reported as the operating point. Such a step
    is rejected and retried with a shorter step, like a corrector failure. A
    correction on the traced branch is second order in the step, a small
    fraction of it.

    The returned ``state`` is differentiable with respect to ``params_target``
    in both AD directions (``jax.jacfwd`` / ``jax.grad`` through the call): the
    path is traced on the inputs' values, and the state carries the
    implicit-function derivative at the target. It does not trace under
    ``jax.jit``, whose step control reads Python floats.

    Returns
    -------
    ArclengthResult
    """
    ptc_kwargs = dict(ptc_kwargs or {})
    tol = float(ptc_kwargs.get("tol", tol))
    nonneg = ptc_kwargs.get("nonneg", nonneg)
    params_known, dtheta, z, scale = _path_values(params_known, params_target, y_known, scale)
    if kernels is None:
        corrector, tangent, init_tangent = make_arclength_kernels(rhs, scale, ptc_kwargs)
    else:
        corrector, tangent, init_tangent = kernels
    mask = nonneg_mask(nonneg, int(z.shape[0]))
    s = 0.0
    tz, ts = init_tangent(z, params_known, dtheta)
    dsig = float(dsigma0)
    ncorr = [0]
    s_max = 0.0
    last_rF = jnp.asarray(jnp.inf)
    recorder = _BranchRecorder(record_branch, y_known)
    fold_hit = [False, 0.0]  # (fold detected, fold s_max)

    def _correct(z0, s0, uz, us, tzc, tsc, ds):
        zc, sc, A = z0, s0, None
        rF = jnp.asarray(jnp.inf)
        for _ in range(int(corrector_iters)):
            zc, sc, rF, A = corrector(zc, sc, params_known, dtheta, uz, us, tzc, tsc, ds)
            ncorr[0] += 1
            zc = clamp_nonneg(zc, mask)
            if float(rF) < tol:
                return zc, sc, rF, A, True
        return zc, sc, rF, A, False

    def _land_on_target(z, s, tz, ts, dsig, s_new, zc, rF, s_max):
        """Secant/bisection on the arclength step once the branch has crossed
        ``s = 1``, to land the reported operating point exactly on the target
        rather than one arclength step past it (the augmented corrector stays
        well-conditioned, unlike a natural-parameter solve). Returns
        ``(z_land, r_land, status, s_max)`` for the caller to package."""
        d_lo, s_lo, d_hi, s_hi = 0.0, s, dsig, s_new
        zp, rp = zc, rF
        for _ in range(12):
            dt = d_lo + (d_hi - d_lo) * (1.0 - s_lo) / max(s_hi - s_lo, 1e-12)
            zp0 = clamp_nonneg(z + dt * tz, mask)
            zp, sp, rp, _, cc = _correct(zp0, s + dt * ts, z, s, tz, ts, dt)
            spf = float(sp)
            if cc and abs(spf - 1.0) < s_tol:
                break
            if spf < 1.0:
                d_lo, s_lo = dt, spf
            else:
                d_hi, s_hi = dt, spf
        if float(rp) >= tol:
            return zp, rp, "failed", max(s_max, 1.0)
        zp, rp, on_target, n = _onto_target(
            corrector, (params_known, dtheta), zp, sp, iters=corrector_iters, tol=tol, mask=mask
        )
        ncorr[0] += n
        return zp, rp, "converged" if on_target else "failed", max(s_max, 1.0)

    def _result(state, res, status, smax, step):
        y_star = jax.lax.stop_gradient(state)
        return ArclengthResult(
            _ift_state(rhs, None, y_star, params_target),
            res,
            status,
            float(smax),
            step,
            ncorr[0],
            recorder.result(),
        )

    for step in range(int(max_steps)):
        ts_prev = float(ts)
        zc = z + dsig * tz
        sc = s + dsig * ts
        zc = clamp_nonneg(zc, mask)
        z_start, s_start = zc, sc
        zc, sc, rF, A, conv = _correct(zc, sc, z, s, tz, ts, dsig)
        if conv:
            correction = jnp.sqrt(jnp.sum((zc - z_start) ** 2) + (sc - s_start) ** 2)
            conv = float(correction) <= max_correction * dsig
        if not conv:
            dsig *= ds_shrink
            if dsig < dsigma_min:
                st, sm = ("past_fold", fold_hit[1]) if fold_hit[0] else ("failed", s_max)
                return _result(scale * z, last_rF, st, sm, step)
            continue
        s_new = float(sc)
        # Reachable: the branch crosses s=1 while still advancing forward -- land
        # exactly on the target (see _land_on_target).
        if (not fold_hit[0]) and (s < 1.0 <= s_new) and ts_prev > 0.0:
            zp, rp, status, smax = _land_on_target(z, s, tz, ts, dsig, s_new, zc, rF, s_max)
            return _result(scale * zp, rp, status, smax, step)
        z, s = zc, sc
        last_rF = rF
        s_max = max(s_max, s)
        recorder.record(s, scale * z)
        tz, ts = tangent(A, tz, ts)
        # Fold: the s-velocity actually REVERSED (the branch reached its nose and
        # turned back) while short of the target -- a saddle-node bifurcation, so no
        # operating point exists at ``params_target`` (the system is past the
        # survival limit). Only a true sign change qualifies: ``ts`` dips small and
        # *recovers* in high-sensitivity regions of a perfectly reachable branch (a
        # marginally-stable operating point that does exist), so a small-``ts`` test
        # would wrongly exclude real operating points.
        if ts_prev > 0.0 and float(ts) <= 0.0 and s_max < 1.0 - fold_margin:
            if record_branch:
                if not fold_hit[0]:  # note the fold, but keep tracing the unstable arm
                    fold_hit[0], fold_hit[1] = True, s_max
            else:
                return _result(scale * z, rF, "past_fold", s_max, step)
        dsig = min(dsig * ds_grow, dsigma_max)
    st, sm = ("past_fold", fold_hit[1]) if fold_hit[0] else ("failed", s_max)
    return _result(scale * z, last_rF, st, sm, max_steps)


def _path_values(params_known, params_target, y_known, scale):
    """The values an arclength path is traced on, detached from any derivative.

    The path's step control reads them as Python floats, so it cannot run on
    traced values; the state it reaches carries its derivative through the
    implicit-function rule at ``params_target`` instead (``_ift_state``), which
    the caller applies to the traced ``params_target``.

    Returns
    -------
    (params_known, dtheta, z, scale)
        The known point's parameters, the step ``params_target - params_known``,
        the known state scaled by ``scale``, and ``scale`` (by default
        ``max(|y_known|, 1e-3)``).
    """
    params_known, params_target, y_known = jax.lax.stop_gradient(
        (params_known, params_target, jnp.asarray(y_known))
    )
    scale = jnp.maximum(jnp.abs(y_known), 1.0e-3) if scale is None else jax.lax.stop_gradient(scale)
    return params_known, params_target - params_known, y_known / scale, scale


def _onto_target(corrector, path, zc, sc, *, iters, tol, mask):
    """Newton steps on ``F(y, s) = 0`` with ``s`` held at the target ``s = 1``.

    The arclength ``corrector`` with the constraint row ``s - 1 = 0`` in place of
    the arclength one, so a point landed within ``s_tol`` of the target is moved
    onto it rather than reported a fraction of a step away (at parameters that
    are not the target's, while its gradient is the target's).

    Parameters
    ----------
    corrector : callable
        The corrector of :func:`make_arclength_kernels`.
    path : tuple
        ``(params_known, dtheta)`` of the continuation.
    zc, sc : jnp.ndarray
        The scaled state and continuation parameter landed near the target.
    iters : int
        Newton step cap.
    tol : float
        Scaled residual to reach at ``s = 1``.
    mask : jnp.ndarray or None
        The non-negativity mask (:func:`nonneg_mask`).

    Returns
    -------
    (z, residual, converged, steps)
        The residual is taken at ``s = 1``.
    """
    free = jnp.zeros_like(zc)
    rF = jnp.asarray(jnp.inf)
    for step in range(int(iters)):
        at_target = abs(float(sc) - 1.0) <= 1e-12
        zn, sn, rF, _ = corrector(zc, sc, *path, zc, 1.0, free, 1.0, 0.0)
        if at_target and float(rF) < tol:
            return zc, rF, True, step + 1
        zc, sc = clamp_nonneg(zn, mask), sn
    return zc, rF, False, int(iters)


@functools.partial(jax.custom_jvp, nondiff_argnums=(0, 1))
def _ift_state(rhs, jac_fn, y_star, params):
    """Identity in ``y_star``; defines the parameter sensitivity by the IFT.

    Returns the converged ``y_star`` unchanged, but attaches the parameter
    sensitivity through the implicit function theorem so the steady state is
    differentiable with respect to ``params`` in **both** AD directions. The
    custom JVP gives the forward-mode sensitivity ``dy = -J^{-1}(dF/dparams)``;
    because that map is *linear in the input tangent*, JAX transposes it
    automatically to recover the reverse-mode gradient ``-(dF/dparams)^T J^{-T}g``
    -- so one rule serves forward (``jax.jvp`` / ``jacfwd``, the many-output
    sensitivity-screen direction) and reverse (``jax.grad`` / ``jacrev``, the
    calibration-gradient direction) alike. The (already-converged) ``y_star``
    input carries no tangent: the root does not depend on the initial guess.

    ``J = dF/dy`` is full rank for every shipped/validated model at its operating
    point, where ``jnp.linalg.solve`` is exact (and equals the plain solve the
    forward PTC step uses, so forward and reverse agree). If ``J`` were
    rank-deficient -- a fully dormant/depleted species contributing a zero row, so
    the root is not locally unique along that null direction -- the IFT sensitivity
    would be undefined, and a sensitivity that moves only such a dormant species is
    not reliable. (A min-norm ``lstsq`` would substitute a different arbitrary
    choice there while risking the full-rank sensitivities, so it is not used.)

    ``jac_fn`` is the steady solve's: a
    :class:`~aquakin.integrate.colored_jacobian.StructuredJacobian` forms ``J``
    from its colours and solves with its linear solver, which are exact; any
    other value (a plant's probed materializer, or ``None``) leaves the dense
    ``jacfwd`` and solve, since a probed pattern is guarded only at the warm start.
    """
    return y_star


@_ift_state.defjvp
def _ift_state_jvp(rhs, jac_fn, primals, tangents):
    y_star, params = primals
    _, dparams = tangents
    # At the steady state F(y*, params) = 0, so J dy + (dF/dparams) dparams = 0
    # (J = dF/dy), giving dy = -J^{-1} (dF/dparams . dparams). The directional
    # parameter derivative dF/dparams . dparams is one forward JVP of the RHS; the
    # input-guess tangent does not enter (the converged root is guess-independent).
    # J and dF are evaluated at the root as a function of ``params`` (this rule
    # applied once more), not at the bare ``y_star``, which carries no tangent:
    # differentiating dy again then includes how the root moves with ``params``,
    # so second and higher derivatives are right. At first order it is the same
    # value, ``y`` being ``y_star``.
    y = _ift_state(rhs, jac_fn, y_star, params)
    _, dF = jax.jvp(lambda p: rhs(y, p), (params,), (dparams,))
    if isinstance(jac_fn, StructuredJacobian):
        J = jac_fn(lambda yy: rhs(yy, params), y)
        return y, -jac_fn.solve(J, dF)
    J = jax.jacfwd(lambda yy: rhs(yy, params))(y)
    # A held state (see release_held_states) keeps its value: tangent 0.
    J, held = release_held_states(J, rhs(y, params))
    dF = jnp.where(held, 0.0, dF)
    # A singular J (a conserved quantity: a tank with no through-flow) makes the
    # root a continuum, so no derivative exists; refuse it rather than return the
    # NaN the solve would give. The check sits on J, which both the tangent and
    # its transpose read: on the returned primal it is dead code in a jitted
    # gradient, and on the tangent it does not survive transposition.
    _, logdet = jnp.linalg.slogdet(J)
    J = eqx.error_if(J, ~jnp.isfinite(logdet), SINGULAR_STEADY_MESSAGE)
    dy = -jnp.linalg.solve(J, dF)
    return y, dy
