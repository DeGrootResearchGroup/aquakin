"""Lean forward-only adaptive ESDIRK integrator (no autodiff through the solve).

A stiff implicit solve through ``diffrax`` carries machinery whose purpose is to
make the *whole solve* differentiable -- an ``optimistix`` root finder, a
``lineax`` linear-solve abstraction, and a checkpointing reverse-mode adjoint
(``custom_vjp``). Tracing all of that dominates compile time (the implicit
scaffolding traces ~10x slower than the bare ODE loop), and it adds runtime
overhead. A **forward-only** plant solve -- one that never needs
``jax.grad`` / ``calibrate`` / ``sensitivity`` of the result -- can skip all of
it: a plain ``lax.while_loop`` running the Kvaerno3 stages with a simplified
Newton iteration and a direct dense ``lu_factor`` / ``lu_solve``.

Two solves share that loop:

- :func:`forward_solve` integrates the state ``y`` alone.
- :func:`staggered_sensitivity_solve` integrates the state together with its
  forward sensitivity ``S = dy/dtheta`` by the **staggered corrector** (Caracotsios
  & Stewart 1985; the CVODES staggered option, Hindmarsh et al. 2005): each
  implicit stage first converges the state, then solves the sensitivity stage --
  which is *linear* in ``S`` -- with the same factorization of
  ``I - h*gamma*J``. See that function for the details.

The per-step Jacobian ``J = df/dy`` is **still computed by autodiff** (forward-mode
``jax.linearize``, materialised by the colored-AD column compression -- the same
exact Jacobian the differentiable path uses, so the step behaviour matches). It
only steers the simplified Newton iterations: every residual is evaluated exactly,
so an approximate ``J`` costs iterations, never accuracy. What is dropped is only
the *adjoint over the whole solve*: the result is **not** differentiable w.r.t.
parameters / initial conditions. So this is an opt-in fast lane for non-AD solves;
any differentiated solve must use the ``diffrax`` path.

The run is faster than the colored ``diffrax`` forward path -- measured ~0.86x
(compile+run) and ~0.88x (run-only) on the full 609-day BSM2 dynamic solve at the
benchmark hourly save grid -- because the lean loop strips the differentiability
scaffolding while the **dense-output continuous extension** (see below) removes
the only remaining per-save penalty. The per-step costs are otherwise the same as
``diffrax`` (both build the colored Jacobian once per step, which XLA fuses into
one batched JVP -- so freezing/reusing it does not help and in fact hurts via
degraded Newton convergence). The compile is also faster, though the margin is
**scale-dependent**: large for small/simple models (where the ``diffrax``
implicit scaffolding dominates the trace) and smaller on a big flowsheet (where
the shared colored-Jacobian + plant-RHS tracing dominates). The trade-off versus
``diffrax`` is the loss of differentiability, so a large *differentiable* solve
(``calibrate`` / ``sensitivity`` / ``jax.grad``) must still use the
``colored_jacobian`` ``diffrax`` path. Results match the ``diffrax`` trajectory to
the same ``rtol`` (the usual step-sequence variation between two valid adaptive
solves).

Output at ``t_eval`` uses a **cubic-Hermite dense output** (the Kvaerno3
continuous extension, :func:`_hermite`): the integrator takes its natural adaptive
steps -- clipped only to the final time ``t1`` -- and every save point falling
inside a step is recovered by interpolation, exactly as the ``diffrax`` path does.
This replaces the earlier step-clipping (a forced step boundary on every save),
whose cost grew with save density and was the dominant reason an earlier version
ran slower than ``diffrax`` at the dense benchmark grid; with dense output the run
time is flat in the number of save points.

This is the **conceptual exception** to the single-source-of-truth solver rule:
unlike every other solve path it does not build a ``diffrax`` solver/controller
(it is a hand-rolled ``lax.while_loop`` precisely to escape that machinery), so it
cannot route through ``build_implicit_solver`` / ``build_step_controller``. Its
Kvaerno3 tableau must therefore be kept consistent with diffrax's ``Kvaerno3`` by
hand. Because it constructs no diffrax solver *object*, the single-source guard in
``tests/unit/test_solver_config_single_source.py`` does not flag it (and it needs
no allowlist entry there).

The method is the L-stable A-stable 3rd-order Kvaerno3 ESDIRK with its embedded
2nd-order error estimate (Kvaerno 2004) and an adaptive step controller
(:class:`StepControl`) with two parts: an error controller -- the I-term
``en^(-1/3)`` with a Soderlind PI memory term ``(en_prev/en)^pi_beta`` (the
proportional part damps the overshoot-then-reject oscillation a bare
I-controller suffers; ``pi_beta=0`` recovers the pure I-controller) -- and a
**Gustafsson-style convergence-aware growth limiter** (the simplified-Newton
contraction rate caps the step growth, so a step is rarely grown into
nonlinear-divergence, the chord's failure mode; diffrax's ``PIDController`` has
no such term, and cannot have one: diffrax hands its controller only the error
estimate, never the Newton contraction rate). An attempt accepted right after a
failed one does not grow the step (Hairer & Wanner's rule after a rejection),
which breaks the reject -> accept -> grow -> reject cycle of an error estimate
that jumps between steps. The default ``maxfac=2.0`` / ``pi_beta=0.08`` were
tuned on the full 609-day BSM2 dynamic run, where they cut the step count ~20%
versus the earlier ``maxfac=5`` pure-I controller (fewer error-test rejections).

Each implicit stage is solved by simplified Newton iteration on its slope ``k``,
stopped by the Hairer-Wanner test ``eta*||h*G*dk|| < _KAPPA`` in the error-test
norm, on the stage-value increment ``h*G*dk``; at very small steps the slope
increment ``dk`` itself is limited too, per day of the solve's clock (see
:func:`_stage_weight`). A first correction small enough is
accepted without a rate estimate, as CVODES and Hairer & Wanner's codes do (see
:func:`_stage_solve`). ``_KAPPA = 0.01`` is the value Hairer & Wanner's SDIRK
code takes at ``rtol = 1e-4``. Where the right-hand side switches branch
often -- the Takacs settler's minimum-flux rule in a sludge blanket whose layers
carry nearly equal fluxes -- the stage iteration's error shifts the timing of the
fast transients the switching produces: on an 8-day dynamic BSM2 run the error
of the worst settler layer fell from ~3% of its peak at 0.1 to ~0.5% at 0.01,
for ~5% more right-hand-side evaluations than at 0.03. The RHS evaluation
(recycle + kinetics), at ~12 per step, is the dominant cost; the per-step
Jacobian factorization is only ~8% (so block / sparse factorization is not worth
it at this scale -- it loses to XLA's dense LU).

The stage iteration is Anderson-accelerated with the step's factorization as the
preconditioner (``_ANDERSON_DEPTH = 2``; see :func:`_stage_solve`). It targets
stages where the Jacobian factored at the step start has gone wrong in a few
directions by the stage value -- the plain iteration then contracts slowly or
stalls at the iteration cap, while the accelerated one removes those directions
in about as many iterations, at no extra derivative evaluations. The
``maxfac`` / ``pi_beta`` tunings above predate it.

References
----------
- Kvaerno, A. (2004). Singly diagonally implicit Runge-Kutta methods with an
  explicit first stage. BIT 44, 489-502.
- Hairer, E. & Wanner, G. (1996). Solving Ordinary Differential Equations II,
  2nd ed., Section IV.8 (simplified Newton convergence test).
- Gustafsson, K. (1994). Control-theoretic techniques for stepsize selection in
  implicit Runge-Kutta methods. ACM TOMS 20(4), 496-517.
- Caracotsios, M. & Stewart, W.E. (1985). Sensitivity analysis of initial value
  problems with mixed ODEs and algebraic equations. Comput. Chem. Eng. 9(4),
  359-365. (The staggered direct sensitivity method.)
- Hindmarsh, A.C. et al. (2005). SUNDIALS: Suite of Nonlinear and
  Differential/Algebraic Equation Solvers. ACM TOMS 31(3), 363-396. (CVODES
  staggered corrector and its sensitivity error norm.)
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import diffrax
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsla

from aquakin.integrate._solver import (
    RESIDUAL_HELD,
    ROUNDING,
    SolveStatus,
    StepTimes,
    recorded_step,
    sample_times,
)
from aquakin.integrate.exact_zeros import couplings, keep_exact_zeros

# --- Kvaerno3 tableau (Kvaerno 2004; coefficients as in diffrax) -------------
_G = 0.43586652150
_A21 = _G
_A31 = (-4 * _G**2 + 6 * _G - 1) / (4 * _G)
_A32 = (-2 * _G + 1) / (4 * _G)
_A41 = (6 * _G - 1) / (12 * _G)
_A42 = -1 / ((24 * _G - 12) * _G)
_A43 = (-6 * _G**2 + 6 * _G - 1) / (6 * _G - 3)
_TH = 1 / (2 * _G)
_AL31, _AL32 = 1.0 - _TH, _TH  # stage-3 predictor
_AL41, _AL42, _AL43 = _A31, _A32, _G  # stage-4 predictor
_C2, _C3, _C4 = 2 * _G, 1.0, 1.0  # stage times
_B = (_A41, _A42, _A43, _G)  # solution weights (stiffly accurate)
_BE = (_A41 - _A31, _A42 - _A32, _A43 - _G, _G)  # embedded-error weights
# Row i holds the explicit part a_ij (j < i) of stage i, and the weights of the
# starting guess for its Newton iteration; stage 0 is the explicit first stage.
_A_ROWS = ((), (_A21,), (_A31, _A32), (_A41, _A42, _A43))
_GUESS_ROWS = ((), (1.0,), (_AL31, _AL32), (_AL41, _AL42, _AL43))
_C = (0.0, _C2, _C3, _C4)

_MAXNEWT = 12
_KAPPA = 1e-2  # simplified-Newton tolerance on the stage value (Hairer eta test)
_ETA_RATE_FLOOR = 1e-3  # floor on (1 - rate) so the Hairer convergence-rate
#                         estimate eta stays finite as the Newton rate -> 1
_SAVE_TIME_RTOL = 1e-12  # relative slack when testing whether a save time falls
#                          within the just-accepted step
_SLOPE_TOL = 1e3  # largest change in a stage's slope, in stage tolerances per day
_HALF_EPS = 0.5 * math.ulp(1.0)  # times |t|: at least half a spacing of t, at most one
_H_TINY = 1e-30  # floor on the step size (days) at t = 0, where the spacing of t is 0
_NONCONVERGED_SHRINK = 0.25  # step factor after a non-converged Newton iteration
_ANDERSON_DEPTH = 2  # Anderson acceleration depth of the stage iteration (0 = off)
_ANDERSON_REG = 1e-10  # relative Tikhonov term on the Anderson least squares


@dataclass(frozen=True)
class StepControl:
    """Step-size control and step budget of the lean ESDIRK loop.

    One value shared by :func:`forward_solve` and
    :func:`staggered_sensitivity_solve`, so the two solves cannot drift in how
    they choose their steps.

    Parameters
    ----------
    h0 : float
        Initial step size, in days.
    theta_target : float
        Target simplified-Newton contraction rate. The convergence-aware limiter
        caps the growth factor at ``theta_target / rate``, so a step whose Newton
        iteration contracted slowly is not grown into divergence.
    safety : float
        Safety factor on the error-controller proposal.
    minfac, maxfac : float
        Bounds on the per-step growth factor.
    pi_beta : float
        Exponent of the Soderlind PI memory term ``(en_prev / en)**pi_beta``;
        ``0`` gives the pure I-controller.
    dtmax : float, optional
        Largest step size, in the solve's time unit. ``None`` leaves the step
        uncapped.
    max_steps : int
        Step budget, counting accepted and rejected steps.
    day : float
        The length of a day in the solve's time unit (24 on an hour clock), which
        puts ``h0`` and the limits per day on that clock: the steps are the same
        whatever unit time is in.
    """

    h0: float = 1e-3
    theta_target: float = 0.3
    safety: float = 0.9
    minfac: float = 0.2
    maxfac: float = 2.0
    pi_beta: float = 0.08
    dtmax: float | None = None
    max_steps: int = 100_000_000
    day: float = 1.0

    def factor(self, en, en_prev, rate, conv, after_failure):
        """Step-size factor after an attempt with error norm ``en``, previous
        accepted error norm ``en_prev`` and Newton contraction rate ``rate``;
        ``after_failure`` says whether the attempt before it failed.

        The error controller is an I-term ``en^(-1/3)`` with the Soderlind PI
        memory term ``(en_prev/en)^pi_beta`` -- the proportional part that damps
        the controller's overshoot-then-reject oscillation a bare I-controller
        suffers. It is combined with the Gustafsson-style convergence-rate
        growth limiter ``theta_target / rate``, which caps growth by the
        simplified-Newton contraction rate so a step is not grown into nonlinear
        divergence. A non-converged attempt (``conv`` false) shrinks the step
        hard. An attempt accepted right after a failed one does not grow the
        step (the rule Hairer & Wanner's codes apply after a rejection): it
        breaks the reject -> accept -> grow -> reject cycle the controller falls
        into when the error estimate jumps between steps.
        """
        ens = jnp.maximum(en, 1e-30)
        f_pi = (en_prev / ens) ** self.pi_beta
        f_err = self.safety * jnp.where(en > 0, ens ** (-1.0 / 3.0) * f_pi, self.maxfac)
        f_conv = jnp.where(rate > 1e-3, self.theta_target / rate, self.maxfac)
        fac = jnp.clip(jnp.minimum(f_err, f_conv), self.minfac, self.maxfac)
        fac = jnp.where(after_failure & (en <= 1.0), jnp.minimum(fac, 1.0), fac)
        return jnp.where(conv, fac, _NONCONVERGED_SHRINK)


class SolveStats(NamedTuple):
    """Step counts of a lean ESDIRK solve (each a 0-d integer array).

    Attributes
    ----------
    attempted : jax.Array
        Steps attempted (accepted plus rejected).
    accepted : jax.Array
        Steps accepted.
    nonconverged : jax.Array
        Attempts rejected because a simplified Newton iteration did not converge
        (or the candidate state was not finite).
    error_rejected : jax.Array
        Attempts whose Newton iterations converged but which failed the error
        test.
    """

    attempted: jax.Array
    accepted: jax.Array
    nonconverged: jax.Array
    error_rejected: jax.Array


class SensitivitySolve(NamedTuple):
    """Result of :func:`staggered_sensitivity_solve`.

    Attributes
    ----------
    ys : jnp.ndarray
        State at the save times, shape ``(n_t, n)``.
    S : jnp.ndarray
        Sensitivity ``dy/dtheta`` at the save times, shape ``(n_t, n, k)``.
    stats : SolveStats
        Step counts of the solve.
    result : SolveStatus
        Whether the solve reached the last save time, with the last step it
        proposed; the caller checks it with
        :func:`~aquakin.integrate._solver.check_solve_result`.
    """

    ys: jnp.ndarray
    S: jnp.ndarray
    stats: SolveStats
    result: SolveStatus


class _Attempt(NamedTuple):
    """One attempted step from ``t`` to ``t + h``."""

    z: Any  # candidate solution at t + h (an array or a tuple of arrays)
    en: jax.Array  # error norm; the step is accepted when en <= 1
    rate: jax.Array  # largest simplified-Newton contraction rate in the step
    conv: jax.Array  # every Newton iteration converged and the candidate is finite
    f0: Any  # slope at t (dense output), same structure as z
    f1: Any  # slope at t + h (dense output)


def _hermite(y0_, y1_, f0_, f1_, h, theta):
    """Cubic Hermite continuous extension on a step ``[t, t+h]`` at fraction
    ``theta`` in ``[0, 1]``. Matches the state and its derivative at both ends
    (3rd-order, the order of the Kvaerno3 method and the same dense output the
    ``diffrax`` path uses). ``f0 = rhs(t, y) = k1`` and ``f1 = rhs(t+h, y1) = k4``
    (the stiffly-accurate last stage is evaluated at the step endpoint, so its
    derivative is the endpoint slope -- no extra RHS evaluation needed)."""
    th2 = theta * theta
    th3 = th2 * theta
    h00 = 2.0 * th3 - 3.0 * th2 + 1.0
    h10 = th3 - 2.0 * th2 + theta
    h01 = -2.0 * th3 + 3.0 * th2
    h11 = th3 - th2
    return h00 * y0_ + h10 * h * f0_ + h01 * y1_ + h11 * h * f1_


def _mean_square(v, scale):
    """``mean((v / scale)**2)`` over the last axis, ``0`` over an empty one (an
    empty state, a plant of only stateless units, has no error to weigh, where
    ``jnp.mean`` would give NaN and reject every step)."""
    if v.shape[-1] == 0:
        return jnp.zeros(v.shape[:-1], v.dtype)
    return jnp.mean((v / scale) ** 2, axis=-1)


def _wrms(v, scale):
    """Weighted root-mean-square norm ``sqrt(mean((v / scale)**2))``."""
    return jnp.sqrt(_mean_square(v, scale))


def _wrms_max_row(v, scale):
    """Largest per-row weighted RMS norm of a ``(k, n)`` block -- the CVODES
    sensitivity norm, so no single parameter's column is averaged away."""
    return jnp.max(jnp.sqrt(_mean_square(v, scale)), initial=0.0)


def _weighted(weights, ks):
    """``sum_j weights[j] * ks[j]`` over the leading ``len(weights)`` stages."""
    return sum(w * k for w, k in zip(weights, ks[: len(weights)], strict=True))


def _anderson_correction(f, dF, dX, valid, weight):
    """The Anderson (Type II) correction for one row of the stage iteration.

    With ``f`` the plain chord step at the current iterate and ``dF`` / ``dX``
    the last differences of steps and iterates (one per row of the history,
    ``valid`` marking the filled ones), returns ``(dX + dF) @ gamma`` with
    ``gamma`` the least-squares fit of ``f`` by ``dF`` in the weighted norm
    (Walker & Ni 2011). The accelerated step is ``f`` minus this.
    """
    A = dF * weight  # (m, n)
    G = A @ A.T
    rhs = A @ (f * weight)
    lam = _ANDERSON_REG * jnp.trace(G) + 1e-300
    G = G * jnp.outer(valid, valid) + jnp.diag(jnp.where(valid, lam, 1.0))
    gamma = jnp.linalg.solve(G, jnp.where(valid, rhs, 0.0))
    return gamma @ (dX + dF)


def _stage_solve(residual, guess, lu, scale):
    """Solve a stage equation ``residual(x) = 0`` with the step's factorization
    ``lu = LU(I - h*G*J)`` (the residual's Jacobian up to the error in ``J``).

    ``lu`` is the step's :class:`_Factor`, with which a state that is exactly zero
    stays so (:func:`~aquakin.integrate.exact_zeros.keep_exact_zeros`), or a bare
    ``lu_factor`` result.

    ``x`` is one stage derivative ``(n,)`` or a ``(k, n)`` block of them, one per
    row; each row is solved with the same factorization. ``scale`` (the shape of
    ``x``, or broadcastable to it) weights the norm: the WRMS norm of a row, the
    largest over rows for a block (the steps pass :func:`_stage_weight`, so the
    test reads the stage-value increment). Each iteration forms the plain step
    ``f = -LU^{-1} residual(x)`` -- the preconditioned residual -- and the
    Hairer-Wanner (ODEs II, IV.8) contraction test reads it: converge when
    ``eta*||f|| < KAPPA``, with ``eta = rate / (1 - rate)`` from the second
    correction on and ``eta = 1`` on the first, which has no rate estimate yet
    (CVODES and Hairer & Wanner's codes also accept a first correction that is
    small enough); diverge when the rate is ``>= 1`` or ``f`` is not finite.
    Accepting the first correction matters near a steady state, where the
    starting guess is already converged: the corrections after it are at
    round-off, and their ratio -- a meaningless rate, often ``>= 1`` -- would
    otherwise declare divergence and hold the step size down.

    With ``_ANDERSON_DEPTH > 0`` the update applied is ``f`` Anderson-accelerated
    (Walker & Ni 2011, Type II, row by row): corrected by the least-squares
    combination of the last ``_ANDERSON_DEPTH`` steps that best cancels it, in the
    norm's weighting. It targets stages where the factored ``J`` has gone wrong
    in a few directions by the stage value -- the stage value has moved across a
    switch in the right-hand side since the step start: the plain iteration
    contracts slowly along them, while the accelerated one removes them in about
    as many iterations as there are such directions. The tests read ``f`` rather
    than the applied update because the accelerated updates are not monotone;
    with ``_ANDERSON_DEPTH = 0`` (the plain simplified Newton, or chord,
    iteration) the two coincide.

    ``scale`` may be a :class:`_StageTest`, whose ``limit`` is the largest entry of
    ``residual(x)`` that may be left unsolved. A step ``f`` measures the distance
    to the root only if the factored ``J`` is near the Jacobian there: where a
    rate turns on a constant far below the tolerance, ``J`` can hold a slope that
    exists only within that constant of the present value, and every ``f`` is then
    tiny while the residual stays large. So a first correction is not accepted
    alone with an entry above ``limit``, and a later one fails the stage if it
    left such an entry above :data:`~aquakin.integrate._solver.RESIDUAL_HELD` of
    itself. An entry whose own correction is below ``rounding`` is not counted: it is the
    rounding of two fast opposite rates, which no correction reduces. A bare ``scale`` tests ``f`` alone.

    Returns
    -------
    x : jnp.ndarray
        The last iterate.
    rate : jax.Array
        The last contraction-rate estimate (``0`` when the first correction
        was accepted).
    conv : jax.Array
        Whether the iteration converged.
    iterations : jax.Array
        The number of iterations taken.
    """
    test = scale if isinstance(scale, _StageTest) else _StageTest(scale, jnp.inf, 0.0)
    scale = test.weight
    depth = _ANDERSON_DEPTH
    # The row count is spelled out rather than ``-1``, which is ambiguous for an
    # empty state (a plant of only stateless units).
    rows = guess.reshape((math.prod(guess.shape[:-1]), guess.shape[-1]))
    weight = 1.0 / jnp.broadcast_to(scale, guess.shape).reshape(rows.shape)
    history = jnp.zeros((rows.shape[0], max(depth, 1), rows.shape[1]), guess.dtype)

    def precondition(r):
        if not isinstance(lu, _Factor):
            return -jsla.lu_solve(lu, r.T).T
        return -keep_exact_zeros(lu.coupled, r, jsla.lu_solve(lu.lu, r.T).T)

    def accelerate(f, x, f_prev, x_prev, dF, dX, it):
        if depth == 0:
            return f, dF, dX
        fresh = it >= 1

        def push(buf, new):
            pushed = jnp.concatenate([new.reshape(rows.shape)[:, None], buf[:, :-1]], axis=1)
            return jnp.where(fresh, pushed, buf)

        dF, dX = push(dF, f - f_prev), push(dX, x - x_prev)
        valid = jnp.arange(depth) < jnp.minimum(it, depth)
        correction = jax.vmap(_anderson_correction, in_axes=(0, 0, 0, None, 0))(
            f.reshape(rows.shape), dF, dX, valid, weight
        )
        return f - correction.reshape(f.shape), dF, dX

    def held(r, f, r_prev, it):
        kept = (it == 0) | (r * r_prev > RESIDUAL_HELD * r_prev**2)
        return jnp.any((jnp.abs(r) > test.limit) & kept & (jnp.abs(f) > test.rounding))

    def cond(c):
        conv, div, it = c[8], c[9], c[5]
        return (~conv) & (~div) & (it < _MAXNEWT)

    def body(c):
        x, f_prev, x_prev, dF, dX, it, dprev, rate, conv, div, r_prev = c
        r = residual(x)
        f = precondition(r)
        d = _wrms_max_row(f, scale)
        # The first correction has no rate estimate: it is accepted on its own
        # size (eta = 1) and reports no rate, so the step-growth limiter is not
        # fed the ratio of two round-off-level corrections.
        rate = jnp.where(it >= 1, d / (dprev + 1e-30), 0.0)
        eta = jnp.where(it >= 1, rate / jnp.maximum(1.0 - rate, _ETA_RATE_FLOOR), 1.0)
        small = (rate < 1.0) & (eta * d < _KAPPA)
        unsolved = held(r, f, r_prev, it)
        conv = small & ~unsolved
        div = ((it >= 1) & ((rate >= 1.0) | (small & unsolved))) | (~jnp.isfinite(d))
        dx, dF, dX = accelerate(f, x, f_prev, x_prev, dF, dX, it)
        return x + dx, f, x, dF, dX, it + 1, d, rate, conv, div, r

    init = (guess, guess, guess, history, history, 0, jnp.inf, 0.0, False, False, guess)
    x, _, _, _, _, it, _, rate, conv, _, _ = jax.lax.while_loop(cond, body, init)
    return x, rate, conv, it


def _stage_weight(scale, h, day):
    """The norm scale of a stage iteration on the slope ``k``.

    ``scale`` is the error-test scale of the stage *value* (``atol + rtol*|y|``).
    A slope increment ``dk`` moves the stage value by ``h*G*dk``, so the test
    reads ``dk`` against ``scale / (h*G)``: the stage-value test of Hairer &
    Wanner and CVODES.

    That test gets easier to pass as the step shrinks. Where an ion is nearly
    exhausted its rate Jacobian is ~1e13 per day, and a stage value well inside
    its tolerance can leave a slope that throws the next steps about: the
    iteration keeps failing and the step stays small. So ``dk`` is also held to
    :data:`_SLOPE_TOL` times ``scale`` per day, which is the stricter of the two
    for a step below ~200 s. ``day`` is the length of a day in the solve's time
    unit, so the test is the same on any clock.
    """
    return jnp.minimum(scale / (h * _G), _SLOPE_TOL * scale / day)


class _StageTest(NamedTuple):
    """What a stage iteration on the slope ``k`` is tested against."""

    weight: jnp.ndarray  # the norm scale of a correction (:func:`_stage_weight`)
    limit: Any  # the residual that would move the state one tolerance over the step
    rounding: Any  # the largest correction that is only rounding of the state


def _stage_test(y, scale, h, day):
    """The :class:`_StageTest` of a step ``h`` from ``y`` whose error test has ``scale``."""
    return _StageTest(_stage_weight(scale, h, day), scale / h, ROUNDING * jnp.abs(y) / h)


def _stages(k1, solve_stage):
    """Run Kvaerno3's implicit stages 2-4 after the explicit first stage ``k1``.

    ``solve_stage(i, acc, guess) -> (k_i, rate, conv, iterations)`` solves implicit stage
    ``i`` given ``acc = sum_{j<i} a_ij k_j`` and the starting guess of its Newton
    iteration. Used for the state and the sensitivity stages alike.

    Returns
    -------
    ks : list of jnp.ndarray
        The four stage derivatives.
    rate : jax.Array
        The largest contraction rate over the implicit stages.
    conv : jax.Array
        Whether every implicit stage converged.
    """
    ks = [k1]
    rates, convs = [], []
    for i in range(1, 4):
        k, rate, conv, _ = solve_stage(i, _weighted(_A_ROWS[i], ks), _weighted(_GUESS_ROWS[i], ks))
        ks.append(k)
        rates.append(rate)
        convs.append(conv)
    rate = jnp.maximum(jnp.maximum(rates[0], rates[1]), rates[2])
    return ks, rate, convs[0] & convs[1] & convs[2]


def _advance(z, ks, h):
    """The step's solution ``z + h*sum(b_i k_i)`` and its embedded error estimate."""
    return z + h * _weighted(_B, ks), h * _weighted(_BE, ks)


class _Tolerances(NamedTuple):
    """The tolerances one step attempt tests against."""

    rtol: Any
    atol: Any
    day: float  # the length of a day in the solve's time unit (StepControl.day)
    sens_rtol: Any = None
    sens_atol: Any = None  # (k, n)


def _state_stages(rhs, args, t, y, h, factor, test, k1):
    """The state stage derivatives of one Kvaerno3 step from ``(t, y)``.

    ``k1`` is the slope there and ``test`` the stage iteration's
    :class:`_StageTest`.

    Returns the four stage derivatives, the four stage values ``Y_i`` (``Y_0 =
    y``; the stiffly-accurate ``Y_3`` is the step's solution), the largest
    contraction rate, and whether every stage converged.
    """

    def solve_stage(i, acc, guess):
        t_i = t + _C[i] * h
        base = y + h * acc
        return _stage_solve(lambda k: k - rhs(t_i, base + h * _G * k, args), guess, factor, test)

    ks, rate, conv = _stages(k1, solve_stage)
    Ys = [y] + [y + h * (_weighted(_A_ROWS[i], ks) + _G * ks[i]) for i in range(1, 4)]
    return ks, Ys, rate, conv


class _Factor(NamedTuple):
    """A step's Newton operator ``M = I - h*G*J``: its LU, and where it is not zero."""

    lu: Any
    coupled: jnp.ndarray


def _factor(jac, t, y, args, h):
    """``LU(I - h*G*J)`` with ``J = jac(t, y, args)``, the step's Newton operator."""
    J = jac(t, y, args)
    M = jnp.eye(J.shape[0], dtype=J.dtype) - h * _G * J
    return _Factor(jsla.lu_factor(M), couplings(M))


def _state_attempt(rhs, jac, args, tol: _Tolerances):
    """Step attempt for the state alone (:func:`forward_solve`), from its slope
    ``k1`` at ``(t, y)``."""

    def attempt(t, y, h, k1):
        factor = _factor(jac, t, y, args, h)
        scale = tol.atol + tol.rtol * jnp.abs(y)
        test = _stage_test(y, scale, h, tol.day)
        ks, _, rate, conv = _state_stages(rhs, args, t, y, h, factor, test, k1)
        y1, err = _advance(y, ks, h)
        conv = conv & jnp.all(jnp.isfinite(y1))
        # k1 (slope at t) and k4 (slope at t+h, the stiffly-accurate endpoint
        # stage) feed the cubic-Hermite dense output, and k4 is the next k1.
        return _Attempt(y1, _wrms(err, scale), rate, conv, ks[0], ks[3])

    return attempt


def _tangent_map(rhs, theta, tangents, t, Y):
    """The sensitivity slope map at ``(t, Y)``: ``S -> J(Y) S_j + f_theta(Y)_j``
    for each row ``j``, from one linearization of ``rhs``."""
    _, lin = jax.linearize(lambda yy, pp: rhs(t, yy, pp), Y, theta)
    return lambda V: jax.vmap(lin)(V, tangents)


def _staggered_attempt(rhs, jac, theta, tangents, tol: _Tolerances, sens_error_control):
    """Step attempt for the state plus its sensitivity, staggered corrector.

    The state stages converge first. Only if they converged and the state passes
    its error test are the sensitivity stages solved; otherwise the attempt is
    rejected on the state alone, without spending the sensitivity work on it.
    With ``sens_error_control`` the sensitivity's error enters the attempt's
    error norm; without it only the state's does. An attempt starts from the
    slopes of the state and of the sensitivity at ``(t, z)``.
    """

    def attempt(t, z, h, slope):
        y, S = z
        k1, K1 = slope
        factor = _factor(jac, t, y, theta, h)
        scale_y = tol.atol + tol.rtol * jnp.abs(y)
        test_y = _stage_test(y, scale_y, h, tol.day)
        ks, Ys, rate_y, conv_y = _state_stages(rhs, theta, t, y, h, factor, test_y, k1)
        y1, err_y = _advance(y, ks, h)
        conv_y = conv_y & jnp.all(jnp.isfinite(y1))
        en_y = _wrms(err_y, scale_y)

        def sensitivity(_):
            scale_S = tol.sens_atol + tol.sens_rtol * jnp.abs(S)
            test_S = _stage_test(S, scale_S, h, tol.day)

            def solve_stage(i, acc, guess):
                # The sensitivity stage is linear in K: K = J(Y_i)(base + h*G*K)
                # + f_theta(Y_i). The chord iteration reuses the state's factor;
                # it converges in one correction when J(Y_i) equals the J that
                # was factored, and in a few when it does not.
                F = _tangent_map(rhs, theta, tangents, t + _C[i] * h, Ys[i])
                base = S + h * acc
                return _stage_solve(lambda K: K - F(base + h * _G * K), guess, factor, test_S)

            KS, rate_S, conv_S = _stages(K1, solve_stage)
            S1, err_S = _advance(S, KS, h)
            conv_S = conv_S & jnp.all(jnp.isfinite(S1))
            return S1, _wrms_max_row(err_S, scale_S), rate_S, conv_S, KS[0], KS[3]

        def skipped(_):
            zeros = jnp.zeros_like(S)
            return S, jnp.zeros_like(en_y), jnp.zeros_like(rate_y), jnp.asarray(True), zeros, zeros

        S1, en_S, rate_S, conv_S, KS1, KS4 = jax.lax.cond(
            conv_y & (en_y <= 1.0), sensitivity, skipped, None
        )
        return _Attempt(
            (y1, S1),
            jnp.maximum(en_y, en_S) if sens_error_control else en_y,
            jnp.maximum(rate_y, rate_S),
            conv_y & conv_S,
            (ks[0], KS1),
            (ks[3], KS4),
        )

    return attempt


def _to_boundary(t, t1, step_ts):
    """The distance from ``t`` to the next time a step must end on, and whether a
    step from ``t`` crosses a jump of the right-hand side's inputs.

    That is ``t1``, or the first time after ``t`` that ``step_ts`` (the
    :func:`~aquakin.integrate._solver.sample_times` of the right-hand side)
    binds a step to, if it comes sooner. A sample within the save-time slack of
    ``t`` counts as reached, since a step that lands on it does so only to
    rounding.
    """
    if step_ts is None:
        return t1 - t, jnp.asarray(False)
    crossing = jnp.asarray(False)
    if isinstance(step_ts, StepTimes):
        boundary, crossing = step_ts.next_boundary(t)
        t1, step_ts = jnp.minimum(t1, boundary), step_ts.ts
        if step_ts.shape[0] == 0:
            return t1 - t, crossing
    i = jnp.searchsorted(step_ts, t + _save_slack(t), side="right")
    upcoming = jnp.where(i < step_ts.shape[0], step_ts[jnp.minimum(i, step_ts.shape[0] - 1)], t1)
    return jnp.minimum(upcoming, t1) - t, crossing


def _finish(zs, sidx, stats, last, max_steps, switches):
    """What :func:`_integrate` returns: the saved rows, the counts and the status.

    A loop that exits before filling every save row (step budget used up, or the
    step size collapsed) must not hand back the zero-initialized rows as if they
    were a solution: they are marked NaN. The failure is reported as a diffrax
    result rather than raised in the program (raising makes JAX log Equinox's
    banner first); the caller checks it with ``check_solve_result``. A loop that
    stops short without using up its steps stalled: the step size collapsed.
    """
    n_save = jax.tree.leaves(zs)[0].shape[0]
    incomplete = sidx < n_save
    filled = jnp.arange(n_save) < sidx

    def mark(buf):
        mask = filled.reshape((n_save,) + (1,) * (buf.ndim - 1))
        return jnp.where(mask, buf, jnp.nan)

    R = diffrax.RESULTS
    result = R.where(
        incomplete & (stats.attempted >= max_steps),
        R.max_steps_reached,
        R.where(incomplete, R.dt_min_reached, R.successful),
    )
    return jax.tree.map(mark, zs), stats, SolveStatus(result, last, True, switches)


def _save_slack(t):
    """How far from a save time ``t`` counts as at it."""
    return _SAVE_TIME_RTOL * jnp.maximum(1.0, jnp.abs(t))


def _record(zs, i, z):
    """The saved values ``zs`` with ``z`` in row ``i``, leaf by leaf."""
    return jax.tree.map(lambda buf, a: buf.at[i].set(a), zs, z)


def _saves_in_step(zs, sidx, t_eval, t, t_new, h, accept, ends):
    """Dense output: on an accepted step, record EVERY save time in ``(t, t_new]``
    by interpolating within the step (a step may span several saves at a sparse
    grid, or none at a dense one).

    ``ends`` holds the values at the step's start and end and their slopes.
    Returns the saved values and the index of the next save time.
    """
    n_save = t_eval.shape[0]

    def in_step(c):
        _, i = c
        upcoming = t_eval[jnp.minimum(i, n_save - 1)]
        return accept & (i < n_save) & (upcoming <= t_new + _save_slack(t_new))

    def save(c):
        saved, i = c
        theta = (t_eval[i] - t) / h
        z = jax.tree.map(lambda a0, a1, s0, s1: _hermite(a0, a1, s0, s1, h, theta), *ends)
        return _record(saved, i, z), i + 1

    return jax.lax.while_loop(in_step, save, (zs, sidx))


def _integrate(attempt, z0, t0, t1, t_eval, control: StepControl, step_ts=None, slope0=None):
    """The adaptive loop: step-size control, dense output and save recording.

    ``attempt(t, z, h) -> _Attempt`` takes one step; every step ends on the
    next of ``step_ts`` it would otherwise pass (:func:`_to_boundary`); ``z`` is an array or a tuple
    of arrays, each recorded at the save times. Returns the saved values (each
    leaf with a leading ``len(t_eval)`` axis), the :class:`SolveStats` and the
    :class:`~aquakin.integrate._solver.SolveStatus` (see :func:`forward_solve`).
    The status records the step the loop would take next, as the
    :class:`~aquakin.integrate._solver.StepRecorder` does for a diffrax solve,
    so a budget that ran out on a collapsed step size is reported as one.

    With ``slope0``, the slope at ``(t0, z0)``, an attempt is given the slope at
    its start, ``attempt(t, z, h, slope)``: the one the last accepted step's
    final stage ended with. That stage is at ``t + h`` and its value is the next
    state, so its slope is the right-hand side there to the stage tolerance,
    on whichever side of an input's jump that time falls. Evaluating it again
    would turn the stage's leftover error, inside its tolerance, into a slope
    error as large as the Jacobian makes it.
    """
    t0 = jnp.asarray(t0, dtype=float)
    t1 = jnp.asarray(t1, dtype=float)
    t_eval = jnp.asarray(t_eval)
    n_save = t_eval.shape[0]
    zs0 = jax.tree.map(lambda a: jnp.zeros((n_save,) + a.shape, a.dtype), z0)
    max_steps = control.max_steps

    def cap(h):
        return h if control.dtmax is None else jnp.minimum(h, control.dtmax)

    # carry: t, z, slope (at (t, z), or None), h_ctrl (unclipped proposal),
    #        save_idx, zs, en_prev (last accepted error, for the PI term), failed
    #        (the last attempt failed), dead, stats, last (the next step proposed,
    #        for check_solve_result)
    def cond(c):
        t, z, slope, h_ctrl, sidx, zs, en_prev, failed, dead, stats, last = c
        return (sidx < n_save) & (~dead) & (stats.attempted < max_steps)

    def body(c):
        t, z, slope, h_ctrl, sidx, zs, en_prev, failed, dead, stats, last = c
        next_save = t_eval[sidx]

        def record_only():
            # already at this save time (e.g. t_eval[0] == t0): record, advance,
            # do not take a (zero-width) step.
            saved = _record(zs, sidx, z)
            return (t, z, slope, h_ctrl, sidx + 1, saved, en_prev, failed, dead, stats, last)

        def do_step():
            # Take the NATURAL adaptive step, clipped only to the final time t1
            # (not to each save). Save points that fall inside the step are
            # recovered by the cubic-Hermite continuous extension below, so the
            # controller keeps its natural step rhythm instead of being forced to
            # plant an extra boundary on every t_eval point (the step-clipping
            # cost at a dense save grid -- issue #386). It is clipped to the
            # inputs' samples, so no step spans a feature between two of them.
            # A jump of the inputs is crossed in a step of its own, kept
            # whatever its error estimate, which leaves the controller as it was.
            to_boundary, crossing = _to_boundary(t, t1, step_ts)
            h = jnp.minimum(h_ctrl, to_boundary)
            a = attempt(t, z, h) if slope is None else attempt(t, z, h, slope)
            crossed = crossing & a.conv
            accept = a.conv & (crossed | (a.en <= 1.0))
            fac = control.factor(a.en, en_prev, a.rate, a.conv, failed)
            fac = jnp.where(crossed, 1.0, fac)
            h_ctrl_new = cap(h_ctrl * fac)
            t_new = jnp.where(accept, t + h, t)
            z_new, slope_new = jax.tree.map(
                lambda new, old: jnp.where(accept, new, old),
                (a.z, None if slope is None else a.f1),
                (z, slope),
            )
            # The PI memory is updated only on accept.
            en_prev_new = jnp.where(accept & ~crossed, jnp.maximum(a.en, 1e-30), en_prev)

            zs_new, sidx_new = _saves_in_step(
                zs, sidx, t_eval, t, t_new, h, accept, (z, z_new, a.f0, a.f1)
            )
            # A step below the spacing of t no longer moves it.
            stuck = h_ctrl_new < jnp.maximum(_HALF_EPS * jnp.abs(t_new), _H_TINY * control.day)
            stats_new = SolveStats(
                stats.attempted + 1,
                stats.accepted + accept.astype(int),
                stats.nonconverged + (~a.conv).astype(int),
                stats.error_rejected + (a.conv & ~accept).astype(int),
            )
            return (
                t_new,
                z_new,
                slope_new,
                h_ctrl_new,
                sidx_new,
                zs_new,
                en_prev_new,
                ~accept,
                dead | stuck,
                stats_new,
                # The step the next attempt takes, as diffrax's controller
                # proposes it (clipped to t1), after this attempt's candidate.
                recorded_step(t_new, jnp.minimum(h_ctrl_new, t1 - t_new), a.z, z_new),
            )

        already = (next_save - t) <= _save_slack(next_save)
        return jax.lax.cond(already, record_only, do_step)

    zero = jnp.array(0)
    h0 = cap(jnp.asarray(float(control.h0) * control.day))
    init = (
        t0,
        z0,
        slope0,
        h0,
        zero,
        zs0,
        jnp.array(1.0),
        jnp.array(False),
        jnp.array(False),
        SolveStats(zero, zero, zero, zero),
        recorded_step(t0, jnp.minimum(h0, t1 - t0), z0),
    )
    *_, sidx, zs, _, _, _, stats, last = jax.lax.while_loop(cond, body, init)
    switches = step_ts.passed(t0, last.t) if isinstance(step_ts, StepTimes) else None
    return _finish(zs, sidx, stats, last, max_steps, switches)


def _solve_state(rhs, jac, y0, args, span, t_eval, tol, control):
    """:func:`_integrate` of the state alone, from its slope at ``span[0]``."""
    t0, t1 = span
    slope0 = rhs(jnp.asarray(t0, dtype=float), y0, args)
    return _integrate(
        _state_attempt(rhs, jac, args, tol),
        y0,
        t0,
        t1,
        t_eval,
        control,
        step_ts=sample_times(rhs),
        slope0=slope0,
    )


def forward_solve(
    rhs: Callable,
    jac: Callable,
    y0: jnp.ndarray,
    args,
    t0,
    t1,
    t_eval: jnp.ndarray,
    *,
    rtol,
    atol,
    control: StepControl = StepControl(),
):
    """Integrate ``dy/dt = rhs(t, y, args)`` from ``t0`` to ``t1``, forward only.

    Parameters
    ----------
    rhs : Callable
        ``rhs(t, y, args) -> dy/dt``. A
        :class:`~aquakin.integrate._solver.SampledCallable` (inputs interpolated
        between samples) has every step end on its samples.
    jac : Callable
        ``jac(t, y, args) -> J`` the dense ``(n, n)`` Jacobian ``df/dy`` (formed
        by colored forward AD by the caller). It only steers the simplified
        Newton iteration, so an approximation costs iterations, not accuracy.
    y0 : jnp.ndarray
        Initial state ``(n,)``.
    args :
        Threaded to ``rhs`` / ``jac`` (the parameter vector) -- a runtime
        argument, so one compile serves a parameter sweep.
    t0, t1 : float or jax.Array
        Integration interval (may be traced).
    t_eval : jnp.ndarray
        Strictly increasing save times in ``[t0, t1]``; the solution is returned
        at exactly these times (by dense output within each step).
    rtol, atol : float or array
        Error tolerances (WRMS norm ``atol + rtol*|y|``).
    control : StepControl, optional
        Step-size controller settings and step budget.

    Returns
    -------
    ys : jnp.ndarray
        Solution at ``t_eval``, shape ``(len(t_eval), n)``; the rows after the
        point where a failed solve stopped are NaN.
    result : SolveStatus
        The diffrax result -- ``successful``, ``max_steps_reached``
        (``control.max_steps`` used up) or ``dt_min_reached`` (the step size fell
        below the spacing of ``t``: the Newton iteration kept failing or the state
        became non-finite) -- with the last step the loop proposed. The solve
        does not raise; the caller checks this with
        :func:`~aquakin.integrate._solver.check_solve_result`, which raises on
        the host (a :class:`~aquakin.integrate._solver.StepCollapseError` when
        the budget ran out on a collapsed step size, or when the step fell
        below the spacing of ``t`` after a finite state), or keeps the check in
        the program under a trace.
    """
    tol = _Tolerances(rtol, jnp.asarray(atol), control.day)
    ys, _, result = _solve_state(rhs, jac, y0, args, (t0, t1), t_eval, tol, control)
    return ys, result


def staggered_sensitivity_solve(
    rhs: Callable,
    jac: Callable,
    y0: jnp.ndarray,
    theta: jnp.ndarray,
    free_idx: jnp.ndarray,
    t0,
    t1,
    t_eval: jnp.ndarray,
    *,
    rtol,
    atol,
    sens_rtol=None,
    sens_atol=None,
    param_scale=None,
    sens_error_control: bool = True,
    control: StepControl = StepControl(),
) -> SensitivitySolve:
    """Integrate ``y`` and its forward sensitivity ``S = dy/dtheta`` (staggered).

    ``S`` obeys the variational equation ``dS/dt = J(t, y) S + f_theta(t, y)``.
    Applying the Kvaerno3 ESDIRK to the augmented system ``[y; S]`` gives, for
    each implicit stage ``i`` with state stage value ``Y_i``, a sensitivity stage
    that is *linear* in its stage derivative ``K``::

        K = J(Y_i) (S_n + h * sum_{j<i} a_ij K_j + h*gamma*K) + f_theta(Y_i)

    The **staggered corrector** solves the state stage first (simplified Newton
    with ``LU(I - h*gamma*J)``, ``J`` at the step start), then this linear stage
    with the **same** factorization, column by column. The residual is evaluated
    exactly -- one linearization of ``f`` at ``(Y_i, theta)`` per stage, pushed
    along the ``k`` parameter columns -- so the result is the augmented-system
    stage to the Newton tolerance, while ``J`` only steers the iterations. No
    second derivatives of ``f`` are formed, so the per-step cost grows with
    ``k`` only through the ``k`` Jacobian-vector products per iteration, never
    through a factorization of the ``n(1+k)`` augmented operator or a probe of
    its coupling blocks.

    The error test bounds both blocks, with the CVODES norm: the step is
    accepted when the state's WRMS error and every sensitivity column's WRMS
    error are below one. The state's error test runs first; a step rejected on
    the state alone is rejected before any sensitivity work is spent on it. With
    ``sens_error_control=False`` (CVODES's ``errconS = false``) only the state's
    error enters the test, so the steps are the state solve's and the
    sensitivity is the converged sensitivity of those steps. The step
    controller is the one :func:`forward_solve` uses, including the
    convergence-aware growth limiter, whose contraction rate covers the state
    and sensitivity iterations.

    Parameters
    ----------
    rhs : Callable
        ``rhs(t, y, theta) -> dy/dt``, depending on ``theta`` wherever the
        parameters enter (so its Jacobian-vector product carries the full
        sensitivity).
        A :class:`~aquakin.integrate._solver.SampledCallable` has every step
        end on its samples, as in :func:`forward_solve`.
    jac : Callable
        ``jac(t, y, theta) -> J`` the ``(n, n)`` Jacobian ``df/dy`` (or an
        approximation; it only steers the iterations).
    y0 : jnp.ndarray
        Initial state ``(n,)``. The initial sensitivity is zero.
    theta : jnp.ndarray
        Parameter vector, shape ``(n_params,)``.
    free_idx : jnp.ndarray
        Integer indices (shape ``(k,)``) of the sensitivity parameters in
        ``theta``.
    t0, t1 : float or jax.Array
        Integration interval (may be traced).
    t_eval : jnp.ndarray
        Strictly increasing save times in ``[t0, t1]``.
    rtol, atol : float or array
        State tolerances (WRMS norm ``atol + rtol*|y|``).
    sens_rtol : float, optional
        Relative tolerance on ``S``; defaults to ``rtol``.
    sens_atol, param_scale : optional
        Absolute tolerance on ``S``; see
        :func:`~aquakin.integrate.forward_sensitivity.sensitivity_atol`
        (default ``atol / |theta_j|`` per column). Without
        ``sens_error_control`` they still set the convergence test of every
        sensitivity stage.
    sens_error_control : bool
        Whether the sensitivity's error enters the error test (default). If
        ``False`` the steps are chosen on the state's error alone -- fewer steps
        when the sensitivity would otherwise force smaller ones, at the cost of
        an uncontrolled sensitivity error.
    control : StepControl, optional
        Step-size controller settings and step budget.

    Returns
    -------
    SensitivitySolve
        ``ys`` ``(n_t, n)``, ``S`` ``(n_t, n, k)``, the step counts and the
        ``result``, which the caller checks as for :func:`forward_solve`.
    """
    from aquakin.integrate.forward_sensitivity import sensitivity_atol

    n = int(y0.shape[0])
    k = int(free_idx.shape[0])
    theta = jnp.asarray(theta)
    atol = jnp.broadcast_to(jnp.asarray(atol, dtype=float), (n,))
    if k == 0:
        tol = _Tolerances(rtol, atol, control.day)
        ys, stats, result = _solve_state(rhs, jac, y0, theta, (t0, t1), t_eval, tol, control)
        return SensitivitySolve(ys, jnp.zeros(ys.shape + (0,), ys.dtype), stats, result)
    # Unit parameter tangents: row j selects free parameter free_idx[j].
    tangents = jnp.zeros((k, theta.shape[0]), theta.dtype).at[jnp.arange(k), free_idx].set(1.0)
    atol_S = sensitivity_atol(atol, theta[free_idx], sens_atol=sens_atol, param_scale=param_scale)
    tol = _Tolerances(rtol, atol, control.day, rtol if sens_rtol is None else sens_rtol, atol_S)
    S0 = jnp.zeros((k, n), y0.dtype)  # row j = sensitivity column j
    t_start = jnp.asarray(t0, dtype=float)
    slope0 = (
        rhs(t_start, y0, theta),
        _tangent_map(rhs, theta, tangents, t_start, y0)(S0),
    )
    (ys, Ss), stats, result = _integrate(
        _staggered_attempt(rhs, jac, theta, tangents, tol, sens_error_control),
        (y0, S0),
        t0,
        t1,
        t_eval,
        control,
        step_ts=sample_times(rhs),
        slope0=slope0,
    )
    return SensitivitySolve(ys, jnp.swapaxes(Ss, 1, 2), stats, result)
