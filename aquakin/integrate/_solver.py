"""Solve-time validation, ``atol`` and time-unit resolution, the friendly solve
errors, and the single-source-of-truth implicit solver / step-controller
builders with the ``diffeqsolve`` driver and the chemistry RHS built on them.

Not part of the public API; ``aquakin.integrate._common`` re-exports every name.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import inspect
import math
import warnings
from collections.abc import Callable, Mapping
from typing import Any, Protocol, TypeVar, runtime_checkable

import diffrax
import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import optimistix as optx
from diffrax._root_finder._verychord import _small as _chord_small
from diffrax._root_finder._verychord import _VeryChordState
from diffrax._root_finder._with_tols import use_stepsize_tol
from jax.extend import core as jex_core
from jax.typing import ArrayLike

from aquakin.core.model import CompiledModel
from aquakin.core.tolerance import default_atol
from aquakin.core.tracing import is_traced
from aquakin.integrate._config import (
    FORWARD_DIFF,
    FORWARD_REACTOR_REMEDY,
    PERSISTENT_NEWTON_PLANT_INTEGRATOR,
    PERSISTENT_NEWTON_REACTOR_SETTINGS,
    PERSISTENT_NOT_REUSE,
    IntegratorConfig,
    SolverAttributes,
    SolverSettings,
)
from aquakin.integrate.absent_tangents import StepEquations, restore_absent, stage_increments
from aquakin.integrate.collapse import CollapseDiagnosis
from aquakin.integrate.exact_zeros import ExactZeros
from aquakin.integrate.reused_jacobian import ReusedJacobianKvaerno3

#: What :func:`check_solve_result` passes through unchanged.
_T = TypeVar("_T")


def validate_t_eval(t_eval_arr: jnp.ndarray, t0: float, t1: float) -> None:
    """Validate output times before handing them to ``SaveAt(ts=...)``.

    Diffrax silently returns NaN for save times outside ``[t0, t1]`` or a
    non-ascending sequence, so check here for a clear error instead. Value
    checks run only for concrete (non-traced) ``t_eval``; a traced array
    (e.g. differentiating with respect to the save times) skips them.

    Parameters
    ----------
    t_eval_arr : jnp.ndarray
        Candidate save times.
    t0, t1 : float
        Integration interval bounds.

    Raises
    ------
    ValueError
        If ``t_eval`` is not 1-D, lies outside ``[t0, t1]``, or is not
        strictly ascending.
    """
    if t_eval_arr.ndim != 1:
        raise ValueError(f"t_eval must be 1-D; got shape {tuple(t_eval_arr.shape)}.")
    if is_traced(t_eval_arr):
        return
    t_eval_np = np.asarray(t_eval_arr)
    if t_eval_np.size == 0:
        return
    lo, hi = float(t_eval_np.min()), float(t_eval_np.max())
    if lo < t0 or hi > t1:
        raise ValueError(f"t_eval must lie within t_span [{t0}, {t1}]; got values in [{lo}, {hi}].")
    if t_eval_np.size > 1 and not np.all(np.diff(t_eval_np) > 0):
        raise ValueError("t_eval must be strictly ascending.")


def require_increasing_t_span(t_span) -> tuple[float, float]:
    """Coerce a ``(t_start, t_end)`` pair to floats and require ``t_end > t_start``.

    The single home for the interval check every temporal ``solve`` /
    ``solve_sensitivity`` runs before integrating (a zero- or negative-width
    span makes the solver take no step / step backwards).

    Parameters
    ----------
    t_span : tuple of float
        ``(t_start, t_end)`` integration interval.

    Returns
    -------
    tuple of float
        ``(t0, t1)`` as Python floats.

    Raises
    ------
    ValueError
        If ``t_end`` does not strictly exceed ``t_start``.
    """
    t0, t1 = float(t_span[0]), float(t_span[1])
    if not (t1 > t0):
        raise ValueError(f"t_span end must exceed start; got ({t0}, {t1}).")
    return t0, t1


def _coerce_atol(atol, n_species: int):
    """Validate and normalise an ``atol`` argument.

    Returns either the original scalar or a ``(n_species,)`` JAX array.
    Raises ``ValueError`` if an array of the wrong shape is supplied.
    """
    arr = jnp.asarray(atol)
    _check_atol_values(arr)
    if arr.ndim == 0:
        # A concrete scalar (the reactor-construction path) is returned as a
        # Python float, but a traced value is returned as the 0-d array: calling
        # ``float()`` on a tracer raises a concretization error, which would
        # otherwise prevent jitting a solve whose ``atol`` flows in under tracing.
        if is_traced(arr):
            return arr
        return float(arr)
    if arr.shape != (n_species,):
        raise ValueError(f"atol array must have shape ({n_species},), got {arr.shape}")
    return arr


def _check_atol_values(arr) -> None:
    """Refuse a concrete ``atol`` holding a NaN, an infinity or a negative value.

    Diffrax takes the absolute value of neither tolerance, so a negative one
    lets every step pass on a wrong answer, and a NaN one rejects every step
    until the budget runs out. A traced ``atol`` is not checked.
    """
    if is_traced(arr):
        return
    values = np.asarray(arr, dtype=float)
    if not (np.all(np.isfinite(values)) and np.all(values >= 0.0)):
        raise ValueError(f"atol must be finite and >= 0; got {_atol_text(values)}.")


def _atol_text(values) -> str:
    """A tolerance for a message: the number, or the offending entries of an array."""
    if values.ndim == 0:
        return repr(float(values))
    bad = values[~(np.isfinite(values) & (values >= 0.0))]
    return f"an array containing {bad.tolist()}"


def check_tolerances(rtol, atol) -> None:
    """Refuse tolerances no solve can meet, or that no step can fail.

    ``rtol`` must be finite, ``>= 0`` and below 1 (a relative error of 100% or
    more bounds nothing); ``atol``, when given, finite and ``>= 0``; and the two
    cannot both be zero, since then no step can ever be accepted. ``atol=None``
    is the default floor ``rtol`` times the reference concentrations, which is
    zero exactly when ``rtol`` is.

    Raises
    ------
    ValueError
        If either tolerance is out of range, naming it.
    """
    if not (math.isfinite(rtol) and 0.0 <= rtol < 1.0):
        raise ValueError(f"rtol must be finite, >= 0 and < 1; got {rtol!r}.")
    if atol is None:
        atol_zero = True
    else:
        arr = jnp.asarray(atol)
        _check_atol_values(arr)
        atol_zero = not is_traced(arr) and not np.any(np.asarray(arr) > 0.0)
    if rtol == 0.0 and atol_zero:
        raise ValueError(
            "rtol and atol are both zero, so no step can meet them; give rtol > 0 "
            "or a positive atol."
        )


def is_forward_mode_ad_error(exc: BaseException) -> bool:
    """True if ``exc`` is JAX's rejection of forward-mode autodiff through a
    ``custom_vjp``.

    The default ``RecursiveCheckpointAdjoint`` registers a ``custom_vjp``, so a
    ``jax.jvp`` / ``jax.jacfwd`` through the solve fails with *"can't apply
    forward-mode autodiff (jvp) to a custom_vjp function"*. This is the one
    specific failure the forward-mode sensitivity / DGSM paths convert into
    forward-mode ``diff=`` guidance; matching it narrowly keeps unrelated errors
    (bad shapes, OOM, a bug in the user's ``fn``) from being masked by that hint.
    """
    msg = str(exc).lower()
    return "forward-mode autodiff" in msg and "custom_vjp" in msg


class StepBudgetError(RuntimeError):
    """A solve ran out of integrator steps (its ``max_steps``) before the end
    of its span, found on the host by :func:`check_solve_result`.

    A ``RuntimeError``, so a caller catching that is unaffected; its own type
    lets a caller that skips failed solves (a posterior-predictive draw, a
    multistart start) tell it from a programming error.
    """


class StepCollapseError(StepBudgetError):
    """A solve stopped advancing because its step size had collapsed.

    Raised by :func:`check_solve_result` in place of the plain
    :class:`StepBudgetError` when the budget ran out and the last step the
    controller proposed was at most :data:`COLLAPSED_STEP_SPACINGS` spacings of
    ``t`` (``jnp.spacing(t)``), and in place of Diffrax's generic minimum-step
    error when a solve that stops by itself on a collapsed step
    (:attr:`SolveStatus.stops_on_collapse`) did so. A subclass, so
    ``except StepBudgetError`` still catches it. Raising the budget does not
    help such a solve: the step controller kept shrinking the step without
    satisfying the error test.

    Parameters
    ----------
    message : str
        The error message.
    t : float, optional
        The time the solve stopped at.
    state : pytree, optional
        The state the collapsed step started from, as the solve carries it.

    Attributes
    ----------
    t : float or None
        The time the solve stopped at; ``None`` where it was not recorded.
    state : pytree or None
        The state there, for inspecting which rate turns too sharply;
        ``None`` where it was not recorded.
    """

    def __init__(self, message: str, t: float | None = None, state=None):
        super().__init__(message)
        self.t = t
        self.state = state


#: A failed solve whose last proposed step is at most this many floating-point
#: spacings of ``t`` has collapsed. The PID controller holds a collapsed step
#: near a few spacings (a step that rounds to zero length is accepted with no
#: error, and the next one grows by up to ``factormax``), so the bound sits a
#: decade above that; a solve still taking steps of a thousand spacings has a
#: relative step of ~1e-13 and is reported as an ordinary budget failure.
COLLAPSED_STEP_SPACINGS = 100.0


class LastStep(eqx.Module):
    """The next step a controller proposed: its start ``t``, its length
    ``dt``, whether the step before it ended at a ``finite`` state, and the
    state ``y`` the proposed step starts from."""

    t: jax.Array
    dt: jax.Array
    finite: jax.Array
    y: Any


def _all_finite(y) -> jax.Array:
    return jnp.all(jnp.asarray([jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(y)]))


def recorded_step(t, dt, y, start=None) -> LastStep:
    """The :class:`LastStep` of a proposed step of length ``dt`` from ``t``,
    after a step that ended at ``y`` (any pytree of arrays).

    Shared by :class:`StepRecorder` and the lean ESDIRK loop
    (:mod:`aquakin.integrate.forward_solve`), so both record the same thing
    for :func:`check_solve_result`.

    Parameters
    ----------
    t : jax.Array
        Start of the proposed step.
    dt : jax.Array
        Its length.
    y : pytree
        The state the step before it ended at (a candidate, accepted or not).
    start : pytree, optional
        The state the proposed step starts from: the accepted state at ``t``.
        Defaults to ``y``, for a step whose candidate was accepted.

    Returns
    -------
    LastStep
    """
    t = jnp.asarray(t)
    return LastStep(
        t=t,
        dt=jnp.asarray(dt, dtype=t.dtype),
        finite=_all_finite(y),
        y=y if start is None else start,
    )


def _last_step(t0, t1, y, start=None) -> LastStep:
    t0 = jnp.asarray(t0)
    return recorded_step(t0, jnp.asarray(t1, dtype=t0.dtype) - t0, y, start)


class StepRecorder(diffrax.AbstractAdaptiveStepSizeController):
    """An adaptive step-size controller that records the step it proposes next.

    It delegates every decision to ``controller`` unchanged, so a solve takes
    exactly the same steps, and keeps a :class:`LastStep` beside the inner
    state. A solve saved with ``SaveAt(controller_state=True)`` therefore
    returns where its last step would have started and how long it was, which
    :func:`solve_status` reads so that :func:`check_solve_result` can tell a
    collapsed step size from a long transient. It does no more than that: it
    sets no ``dtmin`` and stops no solve early.
    """

    controller: diffrax.AbstractAdaptiveStepSizeController

    def __init__(self, controller: diffrax.AbstractAdaptiveStepSizeController):
        # Explicit, as ClipStepSizeController's is: the inherited dataclass
        # signature would list the tolerances the properties below delegate.
        self.controller = controller

    @property
    def rtol(self):
        return self.controller.rtol

    @property
    def atol(self):
        return self.controller.atol

    @property
    def norm(self):  # pyright: ignore[reportIncompatibleMethodOverride]  # diffrax declares it a field; ClipStepSizeController does the same
        return self.controller.norm

    def wrap(self, direction):
        """The recorder around the inner controller's ``wrap(direction)``."""
        return eqx.tree_at(lambda s: s.controller, self, self.controller.wrap(direction))

    def init(self, terms, t0, t1, y0, dt0, args, func, error_order):
        """The inner controller's first step, recorded."""
        tnext, state = self.controller.init(terms, t0, t1, y0, dt0, args, func, error_order)
        return tnext, (state, _last_step(t0, tnext, y0))

    def adapt_step_size(
        self, t0, t1, y0, y1_candidate, args, y_error, error_order, controller_state
    ):
        """The inner controller's decision, with the proposed next step recorded."""
        state, _ = controller_state
        keep, next_t0, next_t1, made_jump, state, result = self.controller.adapt_step_size(
            t0, t1, y0, y1_candidate, args, y_error, error_order, state
        )
        # The next step starts from the candidate if it was kept, else from y0.
        start = jax.tree.map(lambda new, old: jnp.where(keep, new, old), y1_candidate, y0)
        recorded = _last_step(next_t0, next_t1, y1_candidate, start)
        return keep, next_t0, next_t1, made_jump, (state, recorded), result


class SolveStatus(eqx.Module):
    """A solve's diffrax ``result`` with the last step its controller proposed.

    What a compiled solve returns beside its outputs for
    :func:`check_solve_result` (built by :func:`solve_status`). ``last_step``
    is ``None`` for a solve whose controller recorded none. ``stops_on_collapse``
    says that the solve stops with ``dt_min_reached`` once its step falls below
    the floating-point spacing of ``t`` (the lean ESDIRK loop of
    ``forward_solve``), rather than spending its budget there, so
    :func:`check_solve_result` can report that stop as a collapse.
    ``switches`` is how many repeating switches of its inputs the solve passed,
    each of which ended a step (:meth:`StepTimes.passed`), ``None`` for a solve
    whose inputs have none.
    """

    result: diffrax.RESULTS
    last_step: LastStep | None = None
    stops_on_collapse: bool = eqx.field(static=True, default=False)
    switches: jax.Array | None = None


def solve_status(sol: diffrax.Solution) -> SolveStatus:
    """The :class:`SolveStatus` of a diffrax solution.

    The last step is found in ``sol.controller_state`` when the solve ran a
    :class:`StepRecorder` (also inside a ``ClipStepSizeController``) and saved
    its controller state (:func:`with_controller_state`); otherwise the status
    carries the ``result`` alone.

    Parameters
    ----------
    sol : diffrax.Solution

    Returns
    -------
    SolveStatus
    """
    recorded = [
        leaf
        for leaf in jax.tree.leaves(sol.controller_state, is_leaf=lambda x: isinstance(x, LastStep))
        if isinstance(leaf, LastStep)
    ]
    return SolveStatus(
        sol.result, recorded[0] if recorded else None, switches=sol.stats.get(_SWITCHES)
    )


#: Where a solution's ``stats`` hold :attr:`SolveStatus.switches`.
_SWITCHES = "repeating_switches"


def with_switches_passed(sol: diffrax.Solution, step_times) -> diffrax.Solution:
    """``sol`` with the repeating switches of ``step_times`` (a :func:`sample_times`)
    it passed in its ``stats``, for :func:`solve_status`; ``sol`` itself when there
    are none to pass."""
    last_step = solve_status(sol).last_step
    if last_step is None or not isinstance(step_times, StepTimes):
        return sol
    passed = step_times.passed(sol.t0, last_step.t)
    return eqx.tree_at(lambda s: s.stats, sol, {**sol.stats, _SWITCHES: passed})


def with_controller_state(saveat: diffrax.SaveAt) -> diffrax.SaveAt:
    """``saveat`` that also saves the controller state, for :func:`solve_status`."""
    return eqx.tree_at(lambda s: s.controller_state, saveat, True)


#: When repeating switches are the cause a solve that ran out of steps names: it passed
#: at least this many, and at least this share of its steps ended on one. After a
#: switch that matters the step takes some 30 more to grow again.
_SWITCHES_TO_NAME = 10
_SWITCH_SHARE_TO_NAME = 0.02


def step_budget_message(max_steps, what: str, switches: float | None = None) -> str:
    """The error raised when a solve runs out of integrator steps, naming the
    remedies (raised by :func:`check_solve_result`). ``switches`` is how many
    repeating switches of its inputs it had passed: when they account for the
    steps, they are the cause named."""
    if (switches or 0) >= max(_SWITCHES_TO_NAME, _SWITCH_SHARE_TO_NAME * max_steps):
        return (
            f"The {what} hit its integrator step budget (max_steps={max_steps}) before "
            f"completing. By then it had passed {switches:.0f} switches of the repeating "
            "on/off expressions in its inputs (step(0.1 - mod(t, 1)), say). It ends a step "
            "on each and can take tens more to grow the step again, so a long run of short "
            "cycles needs a large budget. Raise max_steps "
            "(aquakin.IntegratorConfig(max_steps=...)), shorten t_span, or, where the cycle "
            "hardly matters to the result, write its mean value instead."
        )
    return (
        f"The {what} hit its integrator step budget (max_steps={max_steps}) "
        "before completing. This is almost always a stiff transient, not a "
        "bug. Try, in order: (1) warm-start from a settled state -- for a "
        "plant, pass y0 from plant.run_to_steady_state (or a previous run); "
        "(2) loosen rtol (the default atol already auto-scales to the state "
        "magnitudes); or (3) raise max_steps. If the step size collapsed where "
        "a rate turns sharply (an ion driven onto its solubility, say), let "
        "each implicit stage keep iterating while it converges: build a "
        f"reactor with {PERSISTENT_NEWTON_REACTOR_SETTINGS}, or pass "
        f"{PERSISTENT_NEWTON_PLANT_INTEGRATOR} to Plant.solve "
        f"{PERSISTENT_NOT_REUSE}. If none help, "
        "the model may be genuinely unstable at these parameters/inputs."
    )


def step_collapse_message(
    max_steps,
    what: str,
    where: str = "",
    early: bool = False,
    diagnosis: CollapseDiagnosis | None = None,
) -> str:
    """The error raised when a solve stopped advancing because its step size
    collapsed (:class:`StepCollapseError`), naming what to try.

    ``where`` describes the time and step size the solve stopped at; it is
    empty under tracing, where they cannot be read. ``early`` says
    that the solve stopped by itself there (:attr:`SolveStatus.stops_on_collapse`)
    instead of using up its budget on a step of a few spacings of t.
    ``diagnosis`` (:func:`aquakin.integrate.collapse.diagnose_collapse`) names
    the process whose rate turns most sharply there; when that rate changes by
    more than itself within the solve's tolerance, the advice to let the stage
    solve keep iterating is left out, since it cannot help."""
    if not early:
        stopped = (
            f"its step size fell to the floating-point spacing of t{where}, and it "
            f"then used up its step budget (max_steps={max_steps}) without getting "
            "past that time. A larger max_steps or a looser rtol will not help: no "
            "representable step satisfies the error test there. This happens where "
            "a rate turns more sharply than double precision can resolve at that t "
            "(an ion driven onto its solubility, say)."
        )
    else:
        stopped = (
            f"its step size fell below the floating-point spacing of t{where}, "
            f"so it stopped there, within its step budget (max_steps={max_steps}). A "
            "larger max_steps will not help: the step controller kept shrinking the "
            "step without satisfying the error test. This happens where a rate turns "
            "sharply (an ion driven onto its solubility, say), or where the solution "
            "grows without bound in finite time."
        )
    named = "" if diagnosis is None else f" {diagnosis.text}"
    iterate = (
        ""
        if diagnosis is not None and diagnosis.unresolvable
        else (
            " If the stage root finder is giving up there, "
            f"build a reactor with {PERSISTENT_NEWTON_REACTOR_SETTINGS}, or pass "
            f"{PERSISTENT_NEWTON_PLANT_INTEGRATOR} to Plant.solve {PERSISTENT_NOT_REUSE}."
        )
    )
    return (
        f"The {what} stopped advancing: {stopped}{named}{iterate} If the solve is "
        "a sensitivity or a gradient and the plain solve completes, the "
        "derivative itself jumps faster than the solve can follow: take a "
        "central finite difference of solve instead. See 'Derivatives across a "
        "sharp kink' in the sensitivity analysis guide."
    )


def _collapsed(last_step: LastStep):
    """Whether a recorded last step is at most :data:`COLLAPSED_STEP_SPACINGS`
    floating-point spacings of its ``t`` (any batch shape), after a step that
    ended at a finite state.

    A non-finite input (a NaN state or parameter) also drives the step to
    zero, since every attempt ends at NaN and fails its error test; that is
    not a sharp turn in a rate, so it stays an ordinary budget failure.
    """
    t, dt = last_step.t, last_step.dt
    return last_step.finite & (jnp.abs(dt) <= COLLAPSED_STEP_SPACINGS * jnp.spacing(jnp.abs(t)))


def _stopped_early(status: SolveStatus):
    """Whether a solve that stops by itself on a collapsed step did so
    (``dt_min_reached``) after a step that ended at a finite state; all false
    for any other solve. A non-finite state shrinks the step as far, and stays
    an ordinary failure, as in :func:`_collapsed`."""
    stopped = status.result == diffrax.RESULTS.dt_min_reached
    if not status.stops_on_collapse or status.last_step is None:
        return jnp.zeros_like(stopped)
    return stopped & status.last_step.finite


def check_solve_result(
    result: diffrax.RESULTS | SolveStatus,
    outputs: _T,
    *,
    max_steps,
    what: str,
    diagnose: Callable[[float, Any], CollapseDiagnosis | None] | None = None,
) -> _T:
    """Raise if a solve run with ``throw=False`` did not finish; else return ``outputs``.

    A solve whose ``diffeqsolve`` raises on failure (``throw=True``) does so
    from a JAX callback inside the compiled program, and JAX logs that
    callback's traceback, with Equinox's banner, before the error reaches
    Python. So a compiled solve runs with ``throw=False``, returns its
    ``result`` beside its outputs, and its caller checks it here, on the host.
    A concrete result that is not okay raises: a :class:`StepCollapseError`
    (:func:`step_collapse_message`) when the budget ran out because the step
    size had collapsed, which a :class:`SolveStatus` with a recorded last step
    can tell, or when a solve that stops by itself there did so; a
    :class:`StepBudgetError` with the step-budget message
    (:func:`step_budget_message`) when the budget ran out otherwise; else an
    ``equinox.EquinoxRuntimeError`` (the type ``throw=True`` raised) with
    Diffrax's reason. A traced result (the solve under an outer ``jax.jit`` /
    ``jax.grad`` / ``jax.vmap``) cannot be read on the host, so the check is put
    back into the trace as ``throw=True`` would have put it, with the same two
    messages for a budget that ran out (without the time), and the outputs
    carry it.

    Parameters
    ----------
    result : diffrax.RESULTS or SolveStatus
        The solve's ``result`` (any batch shape), or its :class:`SolveStatus`.
    outputs : pytree
        What the solve returns; passed through.
    max_steps : int
        The step budget, quoted in the message.
    what : str
        A short label for the solve (e.g. ``"batch reactor solve"``).
    diagnose : callable, optional
        ``diagnose(t, state)``: what made the step collapse at ``t``, from the
        state the collapsed step started from
        (:func:`aquakin.integrate.collapse.diagnose_collapse`), or ``None``. Read
        on the host only, when the step size collapsed.

    Returns
    -------
    pytree
        ``outputs`` (under tracing, carrying the runtime check).

    Raises
    ------
    RuntimeError
        If a concrete ``result`` reports a failed solve: a
        :class:`StepCollapseError` when the step size had collapsed (whether
        the solve then stopped by itself or used up its budget), a
        :class:`StepBudgetError` when the budget ran out otherwise, else an
        ``equinox.EquinoxRuntimeError`` (all subclasses).
    """
    status = result if isinstance(result, SolveStatus) else SolveStatus(result)
    result = status.result
    failed = jnp.invert(diffrax.is_okay(result))
    out_of_steps = result == diffrax.RESULTS.max_steps_reached
    collapsed = (
        jnp.zeros_like(out_of_steps)
        if status.last_step is None
        else out_of_steps & _collapsed(status.last_step)
    )
    stopped = _stopped_early(status)
    if is_traced(failed):
        # The budget and an early stop get the same messages as on the host; any
        # other failure keeps Diffrax's own reason.
        outputs = eqx.error_if(outputs, collapsed, step_collapse_message(max_steps, what))
        if status.stops_on_collapse:
            outputs = eqx.error_if(
                outputs, stopped, step_collapse_message(max_steps, what, early=True)
            )
        outputs = eqx.error_if(
            outputs, out_of_steps & ~collapsed, step_budget_message(max_steps, what)
        )
        return result.error_if(outputs, failed)
    failed = np.asarray(failed)
    if not failed.any():
        return outputs
    collapsed = np.asarray(collapsed)
    if collapsed.any():
        assert status.last_step is not None, "a collapse is read from a recorded step"
        i = np.unravel_index(np.argmax(collapsed), collapsed.shape)
        t = float(np.asarray(status.last_step.t)[i])
        dt = float(np.asarray(status.last_step.dt)[i])
        where = (
            f" at t ~ {t:.6g} (a step of {dt:.2g}, against a spacing of {np.spacing(abs(t)):.2g})"
        )
        state = jax.tree.map(lambda leaf: np.asarray(leaf)[i], status.last_step.y)
        diagnosis = None if diagnose is None else diagnose(t, state)
        raise StepCollapseError(
            step_collapse_message(max_steps, what, where, diagnosis=diagnosis), t=t, state=state
        )
    stopped = np.asarray(stopped)
    if stopped.any():
        assert status.last_step is not None, "an early stop is read from a recorded step"
        i = np.unravel_index(np.argmax(stopped), stopped.shape)
        t = float(np.asarray(status.last_step.t)[i])
        dt = float(np.asarray(status.last_step.dt)[i])
        where = f" at t ~ {t:.6g} (a proposed step of {dt:.2g})"
        state = jax.tree.map(lambda leaf: np.asarray(leaf)[i], status.last_step.y)
        diagnosis = None if diagnose is None else diagnose(t, state)
        raise StepCollapseError(
            step_collapse_message(max_steps, what, where, early=True, diagnosis=diagnosis),
            t=t,
            state=state,
        )
    if np.asarray(out_of_steps).any():
        passed = None if status.switches is None else float(np.max(np.asarray(status.switches)))
        raise StepBudgetError(step_budget_message(max_steps, what, passed))
    reason = diffrax.RESULTS[result] if failed.ndim == 0 else "an element of the batch failed"
    # Equinox's error type, as ``throw=True`` raised: callers that recognize a
    # failed solve by it (the calibration multistart) keep doing so.
    raise eqx.EquinoxRuntimeError(f"The {what} stopped before the end of its span: {reason}")


def saved_steps(sol) -> tuple[jnp.ndarray, jnp.ndarray]:
    """The saved times and states ``(sol.ts, sol.ys)`` of a diffrax solve.

    Diffrax types both as optional, ``None`` when the ``SaveAt`` saves no step;
    every caller here saves some (``t1=True`` or ``ts=``), so they are arrays.

    Parameters
    ----------
    sol : diffrax.Solution
        A solve whose ``SaveAt`` saves at least one step.

    Returns
    -------
    ts, ys : jnp.ndarray
        The saved times and the states at them.
    """
    assert sol.ts is not None and sol.ys is not None, "this solve's SaveAt saves steps"
    return sol.ts, sol.ys


@contextlib.contextmanager
def friendly_solve_errors(*, what: str = "solve"):
    """Re-raise an opaque forward-mode AD failure as a domain-level error.

    The failure surfaces from JAX internals with a message a process engineer
    cannot map to a fix. Wrap the *execution* of a solve in
    this context manager -- the call to the jitted solve / ``diffeqsolve``, where
    the failure actually surfaces -- to re-raise it as a plain ``RuntimeError``
    naming the remedy, with the noisy traceback suppressed (``from None``). Any
    other exception propagates unchanged.

    The default ``RecursiveCheckpointAdjoint`` registers a ``custom_vjp``, so
    a ``jax.jacfwd`` / ``jax.jvp`` through the solve fails with JAX's "can't
    apply forward-mode autodiff (jvp) to a custom_vjp function" -- which never
    mentions the cure. It is re-raised naming the forward-mode
    ``settings=aquakin.SolverSettings(diff=...)`` the reactor should be built
    with. (A solve that runs out of steps is reported by
    :func:`check_solve_result`, not here.)

    Parameters
    ----------
    what : str
        A short label for the failing solve (e.g. ``"plant solve"``), used in
        the message.
    """
    try:
        yield
    except Exception as exc:
        if is_forward_mode_ad_error(exc):
            raise RuntimeError(
                f"Forward-mode autodiff (jax.jacfwd / jax.jvp) cannot flow through "
                f"the {what}: the default adjoint (RecursiveCheckpointAdjoint) is "
                "reverse-mode only -- it registers a custom_vjp that rejects forward "
                f"mode. To differentiate in forward mode, {FORWARD_REACTOR_REMEDY}; "
                "or take a reverse-mode gradient (jax.grad / jax.jacrev) instead. "
                f"(aquakin.sensitivity with {FORWARD_DIFF} sets this adjoint for "
                "you.)"
            ) from None
        raise


# Seconds per time unit, for converting a user-supplied ``time_unit`` to a
# model's native (rate-constant) time unit. The keys match
# ``CompiledModel.time_unit`` / ``utils.units.TIME_TOKENS``.
_TIME_UNIT_SECONDS = {"s": 1.0, "min": 60.0, "h": 3600.0, "d": 86400.0}


def native_time_factor(model_time_unit, requested_unit) -> float:
    """Factor ``f`` such that ``t_native = f * t_requested``.

    Converts a time expressed in ``requested_unit`` into the model's native
    (rate-constant) time unit, so a caller can pass ``t_span`` / ``t_eval`` in a
    convenient unit (e.g. hours) and have the solve run with the model's
    unchanged rate constants. Returns ``1.0`` when ``requested_unit is None``
    (no conversion -- the default, native-unit path).

    Parameters
    ----------
    model_time_unit : str or None
        The model's native time unit (``CompiledModel.time_unit``).
    requested_unit : str or None
        The unit the caller's times are in. ``None`` means "native".

    Raises
    ------
    ValueError
        If ``requested_unit`` is unknown, or it is given but the model's own
        time unit could not be inferred (``None``) and so there is no native
        unit to convert to.
    """
    if requested_unit is None:
        return 1.0
    if requested_unit not in _TIME_UNIT_SECONDS:
        raise ValueError(
            f"Unknown time_unit {requested_unit!r}; expected one of {sorted(_TIME_UNIT_SECONDS)}."
        )
    if model_time_unit is None:
        raise ValueError(
            f"Cannot convert times to time_unit={requested_unit!r}: this "
            "model's own time unit could not be inferred from its "
            "rate-constant units (model.time_unit is None), so there is no "
            "native unit to convert to. Pass t_span / t_eval already in the "
            "model's rate-constant time unit and omit time_unit."
        )
    # model_time_unit comes from CompiledModel.time_unit, which only ever
    # returns a known token, so it is guaranteed to be in the table.
    return _TIME_UNIT_SECONDS[requested_unit] / _TIME_UNIT_SECONDS[model_time_unit]


def native_units_per_day(time_unit: str | None) -> float:
    """How many ``time_unit`` there are in a day (24 for hours).

    Dividing a quantity stated per day (a diffusivity in m2/d, a flow in m3/d)
    by it puts the quantity on ``time_unit``; multiplying a rate per
    ``time_unit`` by it gives the rate per day. 1 for a model or plant with no
    time unit, which has no day to convert to.
    """
    return 1.0 if time_unit is None else native_time_factor(time_unit, "d")


def to_native_time(model_time_unit, requested_unit, t_span, t_eval):
    """Scale ``(t_span, t_eval)`` from ``requested_unit`` into native time.

    Returns ``(t_span_native, t_eval_native, factor)`` where ``factor`` is the
    :func:`native_time_factor` (``t_native = factor * t_requested``); divide a
    native-unit result time by it to report back in ``requested_unit``. A
    ``factor`` of ``1.0`` (the ``requested_unit is None`` default, or a unit
    equal to the native one) leaves the inputs untouched.
    """
    factor = native_time_factor(model_time_unit, requested_unit)
    if factor == 1.0:
        return t_span, t_eval, factor
    if t_span is not None:
        t_span = (t_span[0] * factor, t_span[1] * factor)
    if t_eval is not None:
        t_eval = jnp.asarray(t_eval) * factor
    return t_span, t_eval, factor


def warn_if_dtmax_not_rescaled(dtmax, native_unit, requested_unit, factor) -> None:
    """Warn that ``dtmax`` stays in native time when ``time_unit`` rescales the times.

    A solve's ``time_unit=`` converts ``t_span`` / ``t_eval`` into the native
    (rate-constant) unit, but ``dtmax`` caps the integrator's own step, so it is
    always native. A caller who wrote both in the requested unit would get a
    cap off by the unit ratio. Every ``solve`` that takes ``time_unit`` calls
    this, so they flag it alike.

    Parameters
    ----------
    dtmax : float or None
        The step cap, in native time; ``None`` means uncapped (nothing to flag).
    native_unit : str or None
        The model's (or plant's) native time unit.
    requested_unit : str or None
        The ``time_unit`` the solve was given.
    factor : float
        The :func:`native_time_factor` from ``requested_unit`` to native time;
        ``1.0`` means no rescaling (nothing to flag).

    Warns
    -----
    UserWarning
        If ``dtmax`` is set and ``factor`` is not ``1.0``. It points at the
        caller of the ``solve`` that called this.
    """
    if factor == 1.0 or dtmax is None:
        return
    warnings.warn(
        f"dtmax={dtmax} is in the native time unit ('{native_unit}'), but "
        f"solve(time_unit='{requested_unit}') rescales t_span/t_eval; dtmax is NOT "
        f"rescaled. Express dtmax in native units (multiply your intended cap by "
        f"{factor:g}).",
        UserWarning,
        stacklevel=3,
    )


def resolve_state_atol(model, atol, *, rtol):
    """Resolve the ``atol`` for a reactor whose state is one ``(n_species,)``
    concentration vector.

    ``atol=None`` -> the per-component :func:`default_atol` noise floor, ``rtol``
    times the model's reference concentrations (its ``default_concentration``
    values), so tightening ``rtol`` tightens the floor with it, and a g/m³ ASM
    model and a mol/L ozone model each get sensible tolerances without
    hand-tuning. This is the floor for a solve started at the reference scale;
    a reactor whose :func:`atol_reference_scale` is set lowers it at solve time
    for a start below that scale (:func:`state_scaled_atol`). An explicit scalar
    or ``(n_species,)`` array is validated and returned verbatim. Shared by every
    reactor with a single-concentration-vector state (Batch / PFR / Particle /
    CFD); the layered :class:`~aquakin.BiofilmReactor`, whose state spans several
    compartments, uses :func:`resolve_layered_atol` (the same per-component floor,
    tiled across compartments) instead.
    """
    return (
        default_atol(model.default_concentrations(), atol_factor=rtol)
        if atol is None
        else _coerce_atol(atol, model.n_species)
    )


def atol_reference_scale(model, atol) -> float | None:
    """The bulk magnitude a default ``atol`` was resolved at, or ``None``.

    The default floor of :func:`resolve_state_atol` is ``rtol`` times the
    model's reference concentrations. A solve started far below them (an
    experiment at a thousandth of the YAML values) would leave that floor as
    large as the state, and nothing would be controlled; this scale is what
    :func:`state_scaled_atol` compares the starting state with to lower the
    floor in proportion. ``None`` for an explicit ``atol``, which is used as
    given.

    Parameters
    ----------
    model : CompiledModel
        The reactor's model.
    atol : float, array-like or None
        The ``atol`` the reactor was given (``SolverSettings.atol``).

    Returns
    -------
    float or None
        ``max_i |default_concentration_i|`` (``1.0`` when every reference is
        zero, as :func:`default_atol` falls back to unit scale), or ``None``
        when ``atol`` is given.
    """
    if atol is not None:
        return None
    bulk = float(np.max(np.abs(np.asarray(model.default_concentrations(), dtype=float))))
    return bulk if bulk > 0.0 else 1.0


def state_scaled_atol(atol: ArrayLike, y0: ArrayLike, reference_scale: float | None):
    """Lower a default ``atol`` for a start below the model's reference scale.

    Multiplies ``atol`` by ``min(1, max|y0| / reference_scale)``: a start at or
    above the reference scale keeps ``atol`` unchanged (bit for bit), and one
    ``s`` times below it gets a floor ``s`` times smaller, so the solve's
    accuracy follows ``rtol`` whatever the scale of the experiment. A start
    with no nonzero entry has no scale to go by and keeps ``atol``. The factor
    is detached from autodiff, as :func:`default_atol` detaches the floor.

    Parameters
    ----------
    atol : jax.typing.ArrayLike
        The resolved floor (:func:`resolve_state_atol`).
    y0 : jax.typing.ArrayLike
        The starting state, any shape; it may be traced.
    reference_scale : float or None
        :func:`atol_reference_scale`; ``None`` returns ``atol`` unchanged.

    Returns
    -------
    jax.typing.ArrayLike
        The floor for this solve.
    """
    if reference_scale is None:
        return atol
    bulk = jnp.max(jnp.abs(jnp.asarray(y0, dtype=float)))
    factor = jnp.where(bulk > 0.0, jnp.minimum(1.0, bulk / reference_scale), 1.0)
    return jax.lax.stop_gradient(factor) * jnp.asarray(atol, dtype=float)


def resolve_layered_atol(model, atol, n_compartments, *, rtol):
    """Resolve the ``atol`` for a reactor whose state stacks ``n_compartments``
    copies of the model's ``(n_species,)`` concentration vector (the layered
    :class:`~aquakin.BiofilmReactor`: a bulk plus per-depth-layer states).

    ``atol=None`` -> the per-component :func:`default_atol` noise floor tiled
    across every compartment, so each (layer, species) slot gets the same
    per-species floor a single-vector reactor would use -- not a fixed scalar
    that is ~9 orders too tight for g/m3 ASM/ADM states. A scalar broadcasts to
    the whole state; a ``(n_species,)`` array is tiled across the compartments; a
    ``(n_compartments, n_species)`` or flat ``(n_compartments*n_species,)`` array
    is accepted verbatim. Returns the ``(n_compartments, n_species)`` array
    matching the reactor's 2-D compartment state (the sensitivity path flattens
    it for the augmented solve).
    """
    n = model.n_species
    nc = int(n_compartments)
    if atol is None:
        per_species = default_atol(model.default_concentrations(), atol_factor=rtol)  # (n,)
        return jnp.tile(per_species, (nc, 1))
    arr = jnp.asarray(atol, dtype=float)
    if arr.ndim == 0:
        return jnp.full((nc, n), arr)
    if arr.shape == (n,):
        return jnp.tile(arr, (nc, 1))
    if arr.shape == (nc, n):
        return arr
    if arr.shape == (nc * n,):
        return arr.reshape(nc, n)
    raise ValueError(
        f"atol must be a scalar, a ({n},) per-species array, or a "
        f"({nc}, {n}) / ({nc * n},) full-state array; got shape {tuple(arr.shape)}."
    )


def init_atol(reactor: SolverAttributes, atol, resolve, *, state_scaled: bool) -> None:
    """Give ``reactor`` its live ``atol`` (:attr:`SolverAttributes.atol`).

    Parameters
    ----------
    reactor : SolverAttributes
        A reactor :func:`init_solver_settings` has set up.
    atol : float, array-like or None
        ``SolverSettings.atol``: ``None`` for the default floor, which follows
        ``reactor.rtol``.
    resolve : callable
        ``resolve(atol, rtol=...)`` giving the tolerance in the reactor's state
        shape: :func:`resolve_state_atol` or :func:`resolve_layered_atol` with
        the model (and the compartment count) bound.
    state_scaled : bool
        Whether the default floor is lowered for a start below the model's
        reference scale (:func:`atol_reference_scale`, :func:`state_scaled_atol`).

    Raises
    ------
    ValueError
        If ``atol`` does not fit the reactor's state.
    """
    reactor._resolve_atol = resolve
    reactor._default_reference_scale = (
        atol_reference_scale(reactor.model, None) if state_scaled else None
    )
    reactor.atol = atol


def init_solver_settings(reactor: SolverAttributes, model, settings: SolverSettings) -> None:
    """Store the solver settings every reactor shares, on ``reactor``.

    Resolves the public :class:`SolverSettings` (its ``rtol`` and its
    :class:`IntegratorConfig` + :class:`DifferentiationConfig`) into the
    primitive attributes the cache + ``_run_diffeqsolve`` path read:
    ``model``, ``rtol``, ``adjoint`` (the diffrax adjoint object, resolved from
    the differentiation config), ``dtmax``, ``max_steps``, ``order``,
    ``factormax`` and ``solver``, and ``atol_reference_scale`` as ``None``.
    ``atol`` is **not** set here because its resolution depends on the
    reactor's state shape (see :func:`resolve_state_atol` for the single-vector
    case and :func:`resolve_layered_atol` for the layered ones); the caller
    sets it up with :func:`init_atol`, which also sets
    ``atol_reference_scale`` for a reactor whose default ``atol`` follows the
    starting state.
    """
    integrator, diff = settings.integrator, settings.diff
    check_tolerances(float(settings.rtol), settings.atol)
    reactor.model = model
    reactor.rtol = float(settings.rtol)
    reactor._integrator_given = integrator
    reactor.diff = diff
    reactor.adjoint = diff.reactor_adjoint()
    reactor.dtmax = integrator.dtmax
    reactor.max_steps = int(integrator.max_steps)
    reactor.order = int(integrator.order)
    reactor.factormax = integrator.factormax
    reactor.solver = reactor._configured_solver = configured_solver(integrator)
    reactor.atol_reference_scale = None


def validate_C0_params(model, C0, params):
    """Raise ``ValueError`` if ``C0`` / ``params`` do not match the model.

    The shared check every single-vector-state reactor runs at the top of
    ``solve``: ``C0`` is ``(n_species,)`` and ``params`` is ``(n_params,)``,
    and a concrete one holds no NaN or infinity, which would otherwise exhaust
    the step budget and be reported as a stiff transient. A traced value is
    checked for its shape only.
    """
    if C0.shape != (model.n_species,):
        raise ValueError(f"C0 has shape {C0.shape}, expected ({model.n_species},)")
    if params.shape != (model.n_params,):
        raise ValueError(f"params has shape {params.shape}, expected ({model.n_params},)")
    _check_finite_entries("C0", C0, model.species)
    _check_finite_entries("params", params, model.parameters)


def _check_finite_entries(what: str, values, names) -> None:
    """Raise ``ValueError`` naming the entries of a concrete vector that are not finite."""
    if is_traced(values):
        return
    bad = ~np.isfinite(np.asarray(values, dtype=float))
    if bad.any():
        listed = ", ".join(f"{names[i]}={float(values[i])}" for i in np.flatnonzero(bad))
        raise ValueError(f"{what} must be finite; got {listed}.")


# The per-stage Newton (root-find) tolerance is decoupled from the step tolerance
# by this factor: diffrax's stock Kvaerno root finder copies the step tolerances,
# driving each stage solve to full-step accuracy (more Newton iterations than the
# embedded error estimate needs). The step controller still enforces the solution
# accuracy at (rtol, atol); loosening only the per-stage Newton ends each stage
# solve sooner (~15-20% faster on the stiff BSM2 plant, final-state agreement
# ~1e-6).
NEWTON_TOL_FACTOR = 10.0


def _is_stage_equation(args) -> bool:
    """Whether ``args`` are those diffrax passes with a Runge--Kutta stage
    equation, ``(stage index, implicit weight, ...)``: a tuple of eight in slope
    form and seven in increment form. A root find on anything else has no weight."""
    return isinstance(args, tuple) and len(args) in (7, 8)


#: A residual that one correction leaves above this share of itself was not reduced.
RESIDUAL_HELD = 0.5
#: The share of the stage tolerance that an unsolved residual may leave over the step.
UNSOLVED = 0.1
#: A correction that moves a state by less than this share of it is rounding, and so is the
#: residual it comes from: the difference of two fast opposite rates, say. No correction
#: reduces that, and it is not counted as unsolved.
ROUNDING = 1e3 * float(np.finfo(np.float64).eps)


class StageState(_VeryChordState):
    """The chord iteration's state, with the stage equation's last residual and
    whether the correction before it left that residual unsolved."""

    residual: Any
    unsolved: Any


def _with_residual(state) -> StageState:
    """The start ``state`` of an iteration, with no residual known yet."""
    if isinstance(state, StageState):
        return state
    fields = {f.name: getattr(state, f.name) for f in dataclasses.fields(_VeryChordState)}
    zero = jax.tree.map(jnp.zeros_like, state.diff)
    return StageState(**fields, residual=zero, unsolved=jnp.array(False))


class StageChord(diffrax.VeryChord):
    """The stage iteration of every implicit solve: :class:`diffrax.VeryChord`
    with a convergence test that round-off cannot fail.

    From the second iteration on, the test estimates the error still to go from
    the last correction ``d`` (in units of the stage tolerance) and its ratio
    ``r`` to the one before: a geometric series of corrections leaves
    ``d * r / (1 - r)``, and the stage has converged once that is below
    ``kappa``.

    Near a steady state the starting guess is already converged, so both
    corrections are round-off and their ratio is meaningless: often it is above
    1, where the series has no sum. diffrax fails such a stage however small the
    corrections are, the controller shrinks the step, and the solve can use up
    its budget without advancing. Here the test is ``d * r / |1 - r| < kappa``,
    the same estimate and the same limit applied to a growing correction too, so
    a stage at round-off converges. A correction that is small but contracts
    slowly, or that grows by a ratio near 1, still fails, because its estimate is
    large: a small ``d`` alone is not enough.

    The one ratio near 1 that does mean convergence is a correction too small to
    move the iterate: the next residual, and so the next correction, is then the
    same number. Such a stage has converged whatever the ratio says.

    A stage that has not converged by its second iteration fails, unless
    ``persistent=True`` (the opt-in ``IntegratorConfig(persistent_newton=True)``):
    then it iterates for as long as it contracts (``r < 1``), up to the solver's
    ``root_find_max_steps``, after which the stage fails as not converged. Near a
    state where a rate turns sharply -- a dissolved ion driven onto its
    solubility, where the rate Jacobian grows like the inverse of the ion's
    concentration -- the second correction can stay above ``kappa`` at every
    representable step size while contracting by orders of magnitude per
    iteration, and only the persistent iteration gets past it. A stage that
    converges within two iterations ends the same way with either setting, but
    the further stages that converge change which steps the solve takes.

    It also spares each step the operator diffrax never solves with
    (:meth:`init`), which leaves the steps unchanged.
    """

    persistent: bool = eqx.field(static=True, default=False)

    def init(self, fn, y, args, options, f_struct, aux_struct, tags):
        """The iteration's start: the stage equation's Jacobian, factorized.

        diffrax asks for it twice per step: once before its stage loop, at a zero
        implicit weight (``args[1]``, the tableau's diagonal), and once at the
        first implicit stage. At a zero weight the stage equation is explicit and
        its Jacobian is the identity, whatever the right-hand side; only the
        explicit first stage of the first step solves with it. So the Jacobian is
        formed only where the weight is not zero. The weight is the same for every
        solve of a ``vmap`` batch, so the ``lax.cond`` stays one.

        A subclass that forms the Jacobian its own way overrides
        :meth:`linearized`, not this method.
        """
        if "init_state" in options:
            return options["init_state"]
        if not _is_stage_equation(args):
            return _with_residual(self.linearized(fn, y, args, options, f_struct, aux_struct, tags))
        static: list = []

        def formed():
            state = self.linearized(fn, y, args, options, f_struct, aux_struct, tags)
            arrays, rest = eqx.partition(state, eqx.is_array)
            static[:] = [rest]
            return arrays

        # Traced once: its shapes for the other branch, and its program for this
        # one, since tracing the Jacobian is a visible share of a first solve.
        traced, shapes = jax.make_jaxpr(formed, return_shape=True)()

        def replayed():
            leaves = jex_core.jaxpr_as_fun(traced)()
            return jax.tree.unflatten(jax.tree.structure(shapes), leaves)

        def identity():
            # A function operator, not lineax's identity one, which is tagged
            # diagonal: an automatic solver would then factorize it another way.
            eye = lx.FunctionLinearOperator(lambda v: v, jax.eval_shape(lambda: y), tags)
            factor = eqx.filter(self.linear_solver.init(eye, options={}), eqx.is_array)
            blank = jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), shapes)
            start = (factor, blank.diffsize + jnp.inf, blank.diffsize_prev + 1.0)
            return eqx.tree_at(
                lambda s: (s.linear_state[1], s.diffsize, s.diffsize_prev), blank, start
            )

        return _with_residual(
            eqx.combine(jax.lax.cond(args[1] == 0, identity, replayed), static[0])
        )

    def step(self, fn, y, args, options, state: Any, tags):
        """One chord iteration, noting an equation it leaves unsolved.

        The correction ``M^-1 F`` measures how far the iterate is from the root only
        if ``M`` is near the Jacobian there. Where a rate turns on a constant far
        below the tolerance, ``M`` can hold a slope that exists only within that
        constant of the present value: every correction is then tiny, while the
        residual ``F``, in the units of the unknown itself, stays large. An iteration
        that converges shrinks ``F``; ``unsolved`` marks one with an entry of ``F``
        above the tolerance that the last correction did not halve.
        """
        fx, aux = fn(y, args)
        jac, linear_state = state.linear_state
        sol = lx.linear_solve(
            jac, fx, self.linear_solver, state=jax.lax.stop_gradient(linear_state), throw=False
        )
        diff = sol.value
        new_y = jax.tree.map(lambda a, d: a - d, y, diff)
        scale = jax.tree.map(
            lambda a, tol: tol + self.rtol * jnp.abs(a), new_y, self._atol_like(new_y)
        )
        diffsize = self.norm(jax.tree.map(lambda d, s: d / s, diff, scale))
        held = self._held(fx, diff, state.residual, args)
        unsolved = (state.step > 0) & held
        new_state = StageState(
            linear_state=state.linear_state,
            diff=diff,
            diffsize=diffsize,
            diffsize_prev=state.diffsize,
            result=optx.RESULTS.promote(sol.result),
            step=state.step + 1,
            residual=fx,
            unsolved=unsolved,
        )
        return new_y, new_state, aux

    def _held(self, fx, diff, before, args):
        """Whether an entry of the residual was not reduced, and would leave the
        state off by more than ``UNSOLVED`` of the stage tolerance over the step."""
        if not _is_stage_equation(args):
            return jnp.array(False)
        if len(args) == 8:
            *_, prod, _, base, _, control = args
            change, moved = prod(fx, control), prod(diff, control)
        else:
            *_, base, _, _ = args
            change, moved = fx, diff

        def entry(f, last, dy, step, y, tol):
            large = jnp.abs(dy) > UNSOLVED * (tol + self.rtol * jnp.abs(y))
            kept = f * last > RESIDUAL_HELD * last**2
            return jnp.any(large & kept & (jnp.abs(step) > ROUNDING * jnp.abs(y)))

        held = jax.tree.map(entry, fx, before, change, moved, base, self._atol_like(base))
        return jnp.any(jnp.asarray(jax.tree.leaves(held)))

    def _atol_like(self, y):
        """``atol`` for each leaf of ``y``: one value for all, or a matching tree."""
        if jax.tree.structure(self.atol) == jax.tree.structure(y):
            return self.atol
        return jax.tree.map(lambda _: self.atol, y)

    def linearized(self, fn, y, args, options, f_struct, aux_struct, tags):
        """The iteration's start with the Jacobian of ``fn`` at ``y`` formed."""
        return _with_residual(super().init(fn, y, args, options, f_struct, aux_struct, tags))

    def jacobian(self, f, y):
        """``df/dy`` at a flat ``y``, shape ``(n, n)``, formed as this root
        finder forms the stage equation's: dense here."""
        return jax.jacfwd(f)(y)

    def started(self, operator, y):
        """The iteration's start at ``y`` with ``operator``, a lineax operator,
        as the stage equation's Jacobian: factorized, and no iteration taken."""
        arrays, static = eqx.partition(self.linear_solver.init(operator, options={}), eqx.is_array)
        factor = eqx.combine(jax.lax.stop_gradient(arrays), static)
        start = _VeryChordState(
            linear_state=(operator, factor),
            diff=jnp.full(y.shape, jnp.inf, y.dtype),
            diffsize=jnp.array(jnp.inf, dtype=y.dtype),
            diffsize_prev=jnp.array(1.0, dtype=y.dtype),
            result=optx.RESULTS.successful,
            step=jnp.array(0),
        )
        return _with_residual(start)

    def terminate(self, fn, y, args, options, state: Any, tags):
        """Decide whether the chord iteration stops, and how.

        Returns
        -------
        terminate : jax.Array
            ``True`` once the iteration has converged or failed.
        result : optimistix.RESULTS
            ``successful`` unless the linear solve failed or the iteration did
            not converge (``nonlinear_divergence``).
        """
        at_least_two = state.step >= 2
        rate = state.diffsize / state.diffsize_prev
        # NaN (hence not converged) for a non-finite rate or correction.
        remaining = state.diffsize * rate / jnp.abs(1 - rate)
        # A correction too small to move the iterate has nothing left to correct.
        # The next one repeats it exactly, so its rate is 1 and ``remaining`` is
        # not finite, which would read as divergence.
        moved = jax.tree.map(lambda new, step: jnp.any(new + step != new), y, state.diff)
        absorbed = jnp.invert(jnp.any(jnp.asarray(jax.tree.leaves(moved))))
        converged = _chord_small(state.diffsize) | (remaining < self.kappa) | absorbed
        converged = converged & jnp.invert(state.unsolved & jnp.invert(absorbed))
        iterate_on = self.persistent & (rate < 1) & jnp.invert(converged)
        terminate = at_least_two & jnp.invert(iterate_on)
        chord_result = optx.RESULTS.where(
            terminate & jnp.invert(converged),
            optx.RESULTS.nonlinear_divergence,
            optx.RESULTS.successful,
        )
        linsolve_fail = state.result != optx.RESULTS.successful
        result = optx.RESULTS.where(linsolve_fail, state.result, chord_result)
        return linsolve_fail | terminate, result


def _persistent(solver) -> bool:
    """Whether ``solver`` is the opt-in persistent-Newton canonical solver."""
    return (
        isinstance(solver, diffrax.AbstractImplicitSolver)
        and isinstance(solver.root_finder, StageChord)
        and solver.root_finder.persistent
    )


def _without_tolerances(solver) -> bool:
    """Whether ``solver`` is :func:`configured_solver`'s persistent one before its
    root finder was given tolerances. Afterwards it is a solver like any other:
    building from it again must not replace its (perhaps coloured) root finder."""
    return _persistent(solver) and solver.root_finder.rtol is use_stepsize_tol


def configured_solver(integrator: IntegratorConfig) -> diffrax.AbstractSolver | None:
    """The solver object an :class:`IntegratorConfig` asks for.

    ``integrator.solver`` when given; otherwise ``None`` (the canonical solver
    of ``order``, built by :func:`build_implicit_solver`), unless
    ``persistent_newton`` is set: then the canonical solver of ``order`` with a
    persistent :class:`StageChord`; or ``reuse_jacobian``: then
    :class:`~aquakin.integrate.reused_jacobian.ReusedJacobianKvaerno3` with one. Its tolerances are placeholders (diffrax
    copies the step controller's); :func:`build_implicit_solver` replaces the
    root finder with one at the decoupled per-stage tolerance, as for the
    default solver, so it reaches every solve that honours ``solver``.

    Parameters
    ----------
    integrator : IntegratorConfig

    Returns
    -------
    diffrax.AbstractSolver or None
    """
    if not (integrator.persistent_newton or integrator.reuse_jacobian):
        return integrator.solver
    rf = diffrax.with_stepsize_controller_tols(StageChord)(persistent=True)
    if integrator.reuse_jacobian:
        return ReusedJacobianKvaerno3(root_finder=rf)
    return _canonical_solver(integrator.order)(root_finder=rf)


# The fixed set of ESDIRK orders any implicit solve may use, keyed by order. This
# is the ONLY place aquakin constructs a diffrax ESDIRK solver *object*: every
# solve path gets its solver from build_implicit_solver, which builds from this
# table, so the solver mode cannot drift between the reactor and plant paths
# (Kvaerno5 is the robust default; Kvaerno3 does less linear algebra per step).
# Enforced by tests/unit/test_solver_config_single_source.py.
_CANONICAL_SOLVERS = {3: diffrax.Kvaerno3, 5: diffrax.Kvaerno5}
# The order of diffrax's cubic Hermite dense output (see outruns_dense_output).
_HERMITE_ORDER = 3


def _canonical_solver(order):
    """The canonical ESDIRK class of ``order``, refusing any other order."""
    if order not in _CANONICAL_SOLVERS:
        raise ValueError(f"order must be one of {sorted(_CANONICAL_SOLVERS)}; got {order!r}.")
    return _CANONICAL_SOLVERS[order]


def build_implicit_solver(
    rtol,
    atol,
    *,
    order=5,
    solver: diffrax.AbstractSolver | None = None,
    colored_root_finder=None,
    force_root_finder=False,
    linear_solver=None,
) -> diffrax.AbstractSolver:
    """The single source of truth for the implicit ODE solver, shared by EVERY
    aquakin solve so the forward and discrete-adjoint paths cannot silently drift.

    Both :func:`_run_diffeqsolve` (the forward path) and the discrete-adjoint
    forward pass (:func:`~aquakin.integrate.discrete_adjoint.esdirk_adjoint_solve`)
    build their solver here, so a per-step optimization -- the decoupled Newton
    tolerance, a colored root finder, a different ESDIRK order -- lands in one
    place and automatically reaches both modes.

    Parameters
    ----------
    rtol, atol : float
        Step-size tolerances; the per-stage Newton tolerance is these loosened by
        :data:`NEWTON_TOL_FACTOR` unless a ``colored_root_finder`` is given.
    order : int
        ESDIRK order to build when ``solver`` is ``None`` -- a key into
        :data:`_CANONICAL_SOLVERS` (``5`` -> ``Kvaerno5``, the robust default;
        ``3`` -> ``Kvaerno3``, less linear algebra per step). This is how an
        internal caller selects the solver order without constructing the diffrax
        object itself (so construction stays funneled here).
    solver : diffrax.AbstractSolver, optional
        A user-supplied ESDIRK solver -- the one escape hatch (e.g.
        ``Plant.solve(integrator=IntegratorConfig(solver=...))``). Overrides ``order``. ``None`` builds the
        canonical solver of ``order``.
    colored_root_finder : diffrax root finder, optional
        A sparsity-colored root finder (``ColoredVeryChord``) that materializes the
        per-step implicit Jacobian by one JVP per color instead of a dense
        ``jacfwd``. When given it is used verbatim (its own tolerances stand).
    force_root_finder : bool
        When ``True`` (the discrete-adjoint forward, which pairs the solver with a
        step-clipping controller that needs explicit root-finder tolerances), the
        decoupled root finder is injected even into a *supplied* ``solver``. When
        ``False`` (the forward path) a supplied ``solver`` is honoured verbatim --
        its own root finder is left untouched -- and only the *default* solver gets
        the decoupled root finder.
    linear_solver : lineax.AbstractLinearSolver, optional
        A custom linear solver for the decoupled root finder's per-stage solve.
        The forward-sensitivity augmented ``[y; S]`` solve passes the block-arrow
        :class:`~aquakin.integrate._simultaneous_corrector.SimultaneousCorrector`
        here so the decoupled Newton uses the factor-once-reuse linear algebra.
        Ignored when ``colored_root_finder`` is given (that root finder carries
        its own solver).
    """
    persistent = _persistent(solver)
    if colored_root_finder is not None:
        rf = colored_root_finder
        if persistent:
            rf = dataclasses.replace(rf, persistent=True)
    else:
        rf = StageChord(
            persistent=persistent,
            rtol=NEWTON_TOL_FACTOR * rtol,
            atol=NEWTON_TOL_FACTOR * jnp.asarray(atol),  # pyright: ignore[reportArgumentType] -- diffrax annotates atol as float, but a per-species array is what its tolerance check broadcasts against
            linear_solver=ExactZeros() if linear_solver is None else linear_solver,
        )
    if solver is None:
        return _canonical_solver(order)(root_finder=rf)
    if force_root_finder or colored_root_finder is not None or _without_tolerances(solver):
        return eqx.tree_at(lambda s: s.root_finder, solver, rf)
    return solver  # forward path: a user-supplied solver is honoured verbatim


@eqx.filter_custom_jvp
def _solver_step(step, operands, stages):
    """``step(operands)``: one solver step, differentiated by the rule below. ``stages``
    gives that rule the step's stage equations (``None``: a step that solves none)."""
    return step(operands)


@_solver_step.def_jvp
def _solver_step_jvp(primals, tangents):
    """The tangent of one solver step, zero for a step whose stage solve failed.

    A step whose stage root find failed is always rejected (diffrax's
    Runge--Kutta step reports an infinite error for it, and the step controller,
    which has no ``dtmin``, rejects an infinite error), so nothing it computed
    reaches the solution and its exact derivative is zero. Its stage values can
    still be NaN -- the root find stopped at an iterate where the right-hand side
    is undefined, such as a negative concentration under a square root -- and
    differentiating that arithmetic gives NaN even against a zero cotangent,
    while optimistix's implicit derivative of the failed root find raises on its
    NaN linear solve. So the derivative of a failed step is never formed:

    - when no step failed, the step's own linearization is applied;
    - otherwise the step is linearized again as a zero-length step from the same
      state (``t1 = t0``), whose stages are the step's accepted start, and the
      tangent of each failed step is set to zero. A step that did not fail (a
      batch under ``vmap`` can hold both) keeps its own length and tangent.

    The choice is a ``lax.cond`` on whether any step of a ``vmap`` batch
    failed, which is not itself batched, so only the branch taken runs. The
    primal is ``step(operands)`` unchanged.

    The derivative of a state that is absent, and stays so, is put back to the exact
    zero it is (:func:`~aquakin.integrate.absent_tangents.restore_absent`).
    """
    flat, treedef = jax.tree.flatten(primals)
    flat_t = treedef.flatten_up_to(tangents)
    moving = [i for i, t in enumerate(flat_t) if t is not None]

    def run(values, zero_length):
        leaves = list(flat)
        for i, v in zip(moving, values, strict=True):
            leaves[i] = v
        step, (terms, t0, t1, *rest), _ = jax.tree.unflatten(treedef, leaves)
        if zero_length is not None:
            t1 = jax.lax.select(zero_length, t0, t1)
        return step((terms, t0, t1, *rest))

    values = [flat[i] for i in moving]
    out, linear = jax.linearize(lambda v: run(v, None), values)
    out_leaves, out_def = jax.tree.flatten(out)
    inexact = [i for i, x in enumerate(out_leaves) if eqx.is_inexact_array(x)]
    failed = out[-1] != diffrax.RESULTS.successful

    def own(t):
        t_leaves = jax.tree.leaves(linear(t))
        return [t_leaves[i] for i in inexact]

    def failed_zero(t):
        _, t_out = jax.jvp(lambda v: run(v, failed), (values,), (t,))
        t_leaves = jax.tree.leaves(t_out)
        return [jnp.where(failed, 0.0, t_leaves[i]) for i in inexact]

    t_moving = [flat_t[i] for i in moving]
    t_inexact = jax.lax.cond(eqxi.unvmap_any(failed), failed_zero, own, t_moving)
    if primals[2] is not None:
        k = out[2]["k"]
        k_at = next(j for j, i in enumerate(inexact) if out_leaves[i] is k)
        fixed = [None if i in moving else leaf for i, leaf in enumerate(flat)]
        equations = StepEquations(fixed, tuple(moving), treedef)
        # The values pass through unchanged, so that a derivative of this rule has its
        # zeros put back in the step's own derivative too.
        kept = restore_absent(equations, 0, (values, k), [out_leaves[i] for i in inexact], k_at)
        for i, v in zip(inexact, kept, strict=True):
            out_leaves[i] = v
        out = jax.tree.unflatten(out_def, out_leaves)
        x = ((values, kept[k_at]), (t_moving, t_inexact[k_at]))
        t_inexact = restore_absent(equations, 1, x, t_inexact, k_at)
    t_out: list = [None] * len(out_leaves)
    for i, t in zip(inexact, t_inexact, strict=True):
        t_out[i] = t
    return out, jax.tree.unflatten(out_def, t_out)


@functools.cache
def _failed_step_constant(cls):
    """A subclass of the Runge--Kutta solver class ``cls`` whose failed steps
    have a zero derivative (:func:`_solver_step_jvp`); its steps are ``cls``'s.
    One class per solver class, so a solve built again compiles nothing new."""

    class _FailedStepConstant(cls):
        def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
            operands = (terms, t0, t1, y0, args, solver_state, made_jump)
            step = eqx.filter_closure_convert(lambda ops: cls.step(self, *ops), operands)
            return _solver_step(step, operands, stage_increments(cls, terms, t0, t1, y0, args))

    _FailedStepConstant.__name__ = _FailedStepConstant.__qualname__ = (
        f"_FailedStepConstant{cls.__name__}"
    )
    return _FailedStepConstant


def differentiable_through_rejections(solver: diffrax.AbstractSolver) -> diffrax.AbstractSolver:
    """``solver``, with the derivative of a step whose stage solve failed made zero.

    Differentiating a solve through diffrax's own adjoint differentiates every
    attempted step, the rejected ones included; a step whose stage root find
    failed can hold NaN stage values, which would abort or poison the gradient
    though the forward solve only retries with a smaller step. A Runge--Kutta
    solver comes back as :func:`_failed_step_constant` of its class, with the
    same fields, so its steps and forward results are unchanged; any other
    solver is returned as it is.

    Parameters
    ----------
    solver : diffrax.AbstractSolver

    Returns
    -------
    diffrax.AbstractSolver
    """
    if not isinstance(solver, diffrax.AbstractRungeKutta):
        return solver
    fields = {f.name: getattr(solver, f.name) for f in dataclasses.fields(solver) if f.init}
    return _failed_step_constant(type(solver))(**fields)


class SampledCallable(eqx.Module):
    """A function of time whose input is sampled at ``step_ts``.

    An input interpolated between samples (a particle track, a PFR condition
    grid, an influent record) is invisible to the step controller between two
    stages: once the solution is quiet one step can span a short feature of the
    input with no stage inside it, see an error estimate of zero and be
    accepted. A solve given a right-hand side of this type makes every step land
    on ``step_ts`` (:func:`recording_step_controller`), so each piece between
    two samples is integrated on its own. It calls ``fn`` unchanged.

    Parameters
    ----------
    fn : callable
        The function (a right-hand side ``fn(t, y, args)``, or conditions
        ``fn(t)``).
    step_ts : jnp.ndarray
        Ascending sample times, shape ``(n,)``.
    repeats : jnp.ndarray, optional
        Switches of the input that repeat, shape ``(m, 2)``: each row a time and
        a period.
    jumps : jnp.ndarray, optional
        Switches of the input that happen once, ascending, shape ``(k,)``. The
        solve crosses these and each occurrence of ``repeats`` in a step of its
        own (:class:`_CrossJumps`).
    jump_rounding : float, optional
        How far, at most, a switch may lie from the time given for it, beyond
        floating-point rounding (times rounded to some decimals). The step that
        crosses a switch is this much longer either side.
    """

    fn: Callable
    step_ts: jax.Array
    repeats: jax.Array | None = None
    jumps: jax.Array | None = None
    jump_rounding: float = eqx.field(static=True, default=0.0)

    def __call__(self, *args):
        """``fn(*args)``."""
        return self.fn(*args)


#: How far before and after a jump of the input a solve ends a step, relative to
#: the time of the jump. It covers the rounding of the time a switch is worked out
#: at against the time the input switches at, some tens of floating-point spacings,
#: and the state hardly moves over it.
_JUMP_GAP = 1e-14


class StepTimes(eqx.Module):
    """The times the steps of a solve are bound to: they land on ``ts``,
    ascending, and cross each jump of the input, one of ``jumps`` (once) or an
    occurrence of the ``repeats`` (rows of a time and a period), in a step of its
    own, from just before it to just after it (``jump_rounding`` further, see
    :class:`SampledCallable`)."""

    ts: jax.Array
    repeats: jax.Array
    jumps: jax.Array = eqx.field(default_factory=lambda: jnp.zeros((0,)))
    jump_rounding: float = eqx.field(static=True, default=0.0)

    def _gap(self, jump):
        """How far before and after ``jump`` its crossing starts and ends."""
        gap = _JUMP_GAP * jnp.abs(jump)
        return gap + self.jump_rounding if self.jump_rounding else gap

    def with_times(self, times: jax.Array) -> StepTimes:
        """These times and ``times``."""
        merged = jnp.sort(jnp.concatenate([self.ts, times]))
        return StepTimes(merged, self.repeats, self.jumps, self.jump_rounding)

    def next_crossing(self, t) -> tuple[jax.Array, jax.Array]:
        """Where the crossing of the first jump not yet behind ``t`` starts and
        ends; infinite when there is none. A jump is behind ``t`` once a step has
        ended after it, to rounding."""
        at, period = self.repeats[:, 0], self.repeats[:, 1]
        nearest = at + period * jnp.round((t - at) / period)
        candidates = jnp.concatenate([self.jumps, nearest, nearest + period])
        gap = self._gap(candidates)
        ahead = jnp.isfinite(candidates) & (t < candidates + 0.75 * gap)
        jump = jnp.min(jnp.where(ahead, candidates, jnp.inf), initial=jnp.inf)
        gap = jnp.where(jnp.isfinite(jump), self._gap(jump), 0.0)
        return jump - gap, jump + gap

    def next_boundary(self, t) -> tuple[jax.Array, jax.Array]:
        """The next end or start of a crossing after ``t``, and whether ``t`` is
        inside one, so that a step from ``t`` crosses the jump."""
        start, end = self.next_crossing(t)
        inside = t >= start - 0.25 * (end - start) / 2.0
        return jnp.where(inside, end, start), inside

    def passed(self, t0, t) -> jax.Array:
        """How many occurrences of the repeats lie after ``t0`` and up to ``t``."""
        at, period = self.repeats[:, 0], self.repeats[:, 1]
        count = jnp.floor((t - at) / period) - jnp.floor((t0 - at) / period)
        return jnp.sum(jnp.where(jnp.isfinite(count), jnp.abs(count), 0.0))


def merged_step_times(times: jax.Array, own) -> jax.Array | StepTimes:
    """``times`` with those of ``own``, a :func:`sample_times` or ``None``."""
    if own is None:
        return times
    if isinstance(own, StepTimes):
        return own.with_times(times)
    return jnp.sort(jnp.concatenate([own, times]))


def sample_times(fn) -> jax.Array | StepTimes | None:
    """The times a :class:`SampledCallable`'s steps land on, else ``None``.

    Parameters
    ----------
    fn : callable

    Returns
    -------
    jax.Array, StepTimes or None
        :class:`StepTimes` for a callable with jumps or repeats.
    """
    if not isinstance(fn, SampledCallable):
        return None
    if fn.repeats is None and fn.jumps is None:
        return fn.step_ts
    repeats = jnp.zeros((0, 2)) if fn.repeats is None else fn.repeats
    if fn.jumps is None:
        return StepTimes(fn.step_ts, repeats)
    return StepTimes(fn.step_ts, repeats, fn.jumps, fn.jump_rounding)


def with_sample_times(fn: Callable, times: jax.Array) -> SampledCallable:
    """``fn`` with every step also landing on ``times``.

    Merges ``times`` with the sample times ``fn`` already carries, so a
    function sampled on a grid keeps its samples.

    Parameters
    ----------
    fn : callable
        A function of time, or a :class:`SampledCallable`.
    times : jax.Array
        Ascending times, shape ``(m,)``.

    Returns
    -------
    SampledCallable
    """
    if not isinstance(fn, SampledCallable):
        return SampledCallable(fn, times)
    times = jnp.sort(jnp.concatenate([fn.step_ts, times]))
    return SampledCallable(fn.fn, times, fn.repeats, fn.jumps, fn.jump_rounding)


def with_jumps(fn: Callable, times: jax.Array, *, rounding: float = 0.0) -> SampledCallable:
    """``fn`` marked as jumping at ``times``, each crossed in a step of its own.

    Merges ``times`` with the times and jumps ``fn`` already carries.

    Parameters
    ----------
    fn : callable
        A function of time, or a :class:`SampledCallable`.
    times : jax.Array
        Ascending times, shape ``(m,)``.
    rounding : float, optional
        How far, at most, ``times`` may be from the jumps themselves
        (``SampledCallable.jump_rounding``).

    Returns
    -------
    SampledCallable
    """
    if not isinstance(fn, SampledCallable):
        return SampledCallable(fn, jnp.zeros((0,)), jumps=times, jump_rounding=rounding)
    jumps = times if fn.jumps is None else jnp.sort(jnp.concatenate([fn.jumps, times]))
    rounding = max(rounding, fn.jump_rounding)
    return SampledCallable(fn.fn, fn.step_ts, fn.repeats, jumps, rounding)


def outruns_dense_output(solver: diffrax.AbstractSolver) -> bool:
    """Whether ``solver`` is of higher order than the dense output it saves with.

    Diffrax's Kvaerno solvers all interpolate between steps with a cubic Hermite
    polynomial, which is third order. ``Kvaerno3`` matches it, but the larger
    steps of ``Kvaerno4`` / ``Kvaerno5`` leave a value read between two steps
    10 to 500 times less accurate than ``rtol``. A solve with such a solver
    lands its steps on the save times instead (:func:`with_sample_times`), so a
    saved value is a step end, held to ``rtol``.

    Parameters
    ----------
    solver : diffrax.AbstractSolver

    Returns
    -------
    bool
    """
    interpolation = solver.interpolation_cls
    if inspect.ismethod(interpolation):  # the ``from_k`` classmethod of the class
        interpolation = interpolation.__self__
    hermite = interpolation is diffrax.ThirdOrderHermitePolynomialInterpolation
    # ``order`` is typed optional (no Kvaerno returns None); None counts as 0.
    return hermite and (solver.order(None) or 0) > _HERMITE_ORDER


def landing_save_times(fn: Callable, saveat: diffrax.SaveAt, solver) -> Callable:
    """``fn``, with ``saveat``'s times as step boundaries when ``solver`` needs them.

    Parameters
    ----------
    fn : callable
        The right-hand side the solve integrates.
    saveat : diffrax.SaveAt
        The solve's save request.
    solver : diffrax.AbstractSolver
        The solver the solve runs (:func:`outruns_dense_output`).

    Returns
    -------
    callable
        ``fn`` unchanged, or a :class:`SampledCallable` that also lands on the
        save times.
    """
    subs = saveat.subs
    if isinstance(subs, diffrax.SubSaveAt) and subs.ts is not None:
        if outruns_dense_output(solver):
            return with_sample_times(fn, jnp.asarray(subs.ts))
    return fn


def build_step_controller(rtol, atol, *, factormax=None, dtmax=None, norm=None):
    """The single source of truth for the PID step-size controller core, shared by
    the forward solve (which uses it directly) and the discrete adjoint (which
    wraps it in a ``ClipStepSizeController``) -- so ``factormax`` / the tolerances
    cannot drift between the two paths. ``norm`` replaces the controller's
    default root-mean-square error norm (a solve whose state carries rows the
    error test must not read, :class:`SolveAugmentation`); ``None`` keeps it."""
    kw = {} if factormax is None else {"factormax": factormax}
    if norm is not None:
        kw["norm"] = norm
    return diffrax.PIDController(rtol=rtol, atol=atol, dtmax=dtmax, **kw)


@runtime_checkable
class SolveAugmentation(Protocol):
    """A right-hand side that carries more than the state through a solve.

    :func:`_run_diffeqsolve` sets the solve up for ``rhs`` exactly as for a
    plain right-hand side (its solver, its landing and sample times, its
    tolerances), then hands the pieces to ``augment``, which returns the term,
    solver, start, ``atol`` and error norm the solve runs with instead. The
    solve's saved rows are then the augmented state.
    :class:`~aquakin.integrate.quadrature.Quadrature` (running integrals of the
    state, advanced from the solver's own stages) is the one implementation.

    Attributes
    ----------
    rhs : callable
        The state's own right-hand side ``rhs(t, y, args)``.
    """

    rhs: Callable

    def augment(
        self, rhs: Callable, solver: diffrax.AbstractSolver, y0: jnp.ndarray, atol
    ) -> tuple[diffrax.ODETerm, diffrax.AbstractSolver, jnp.ndarray, ArrayLike, Callable]:
        """``(term, solver, y0, atol, norm)`` of the augmented solve, given the
        plain solve's right-hand side (with its landing times), solver, start
        and ``atol``."""
        ...


def recording_step_controller(
    rtol, atol, *, factormax=None, dtmax=None, step_ts=None, norm=None
) -> diffrax.AbstractAdaptiveStepSizeController:
    """:func:`build_step_controller` wrapped in a :class:`StepRecorder`.

    What a solve checked by :func:`check_solve_result` runs, with its
    ``SaveAt`` passed through :func:`with_controller_state`, so a step-size
    collapse is reported as one (:class:`StepCollapseError`). The steps taken
    are those of the bare controller, clipped to land on ``step_ts`` when given.

    Parameters
    ----------
    rtol, atol
        The controller's tolerances.
    factormax, dtmax : float, optional
        Passed to :func:`build_step_controller`.
    norm : callable, optional
        The error norm, passed to :func:`build_step_controller`.
    step_ts : jnp.ndarray or StepTimes, optional
        Ascending times every solve must step to: the samples of an input that
        is interpolated between them (a particle track, a PFR condition grid).
        Without them, once the solution is quiet one step can span a short
        feature of that input with no stage inside it, see an error estimate of
        zero and be accepted. ``None`` forces no step.

    Returns
    -------
    diffrax.AbstractAdaptiveStepSizeController
        The :class:`StepRecorder`, inside a ``diffrax.ClipStepSizeController``
        when ``step_ts`` is given (:func:`solve_status` finds it there).
    """
    recorder = StepRecorder(
        build_step_controller(rtol, atol, factormax=factormax, dtmax=dtmax, norm=norm)
    )
    return landing_controller(recorder, step_ts)


def landing_controller(controller, step_times) -> diffrax.AbstractAdaptiveStepSizeController:
    """``controller``, its steps bound to ``step_times`` (a :func:`sample_times`;
    ``None`` binds none)."""
    if step_times is None:
        return controller
    if isinstance(step_times, StepTimes):
        controller = _CrossJumps(controller, step_times)
        step_times = step_times.ts
        if step_times.shape[0] == 0:
            return controller
    return diffrax.ClipStepSizeController(controller, step_ts=step_times)


class _CrossJumps(StepRecorder):
    """A :class:`StepRecorder`'s steps, crossing each jump of the input in a step
    of its own.

    A step that ends on a jump evaluates its last stage after it, and one that
    starts there may evaluate its first before it. Its error estimate then holds
    the jump, times the step, and where that is large for the tolerance (flow
    into an empty tank) no step size passes. So a step ends just before the jump,
    and the next, over :data:`_JUMP_GAP`, is kept whatever its error estimate:
    the state hardly moves in it, and the steps on either side see one side of
    the jump each. The step after the crossing has the size the controller
    proposed before it.

    ``Kvaerno5`` (``order=5``) has a stage 5 % beyond the end of its step, so its
    steps up to a jump still see it, within the tolerance: it takes more of them.
    """

    step_times: StepTimes

    def __init__(self, controller, step_times: StepTimes):
        self.controller = controller
        self.step_times = step_times

    def wrap(self, direction):
        times = self.step_times
        times = StepTimes(
            times.ts,
            times.repeats * jnp.array([direction, 1]),
            times.jumps * direction,
            times.jump_rounding,
        )
        return _CrossJumps(self.controller.wrap(direction), times)

    def init(self, terms, t0, t1, y0, dt0, args, func, error_order):
        tnext, state = self.controller.init(terms, t0, t1, y0, dt0, args, func, error_order)
        boundary, inside = self.step_times.next_boundary(t0)
        return jnp.minimum(tnext, boundary), (state, inside, tnext - t0)

    def adapt_step_size(
        self, t0, t1, y0, y1_candidate, args, y_error, error_order, controller_state
    ):
        inner, crossing, size = controller_state
        keep, next_t0, next_t1, made_jump, state, result = self.controller.adapt_step_size(
            t0, t1, y0, y1_candidate, args, y_error, error_order, inner
        )
        # A crossing that failed to solve its stages has an infinite error.
        solved = jnp.all(
            jnp.stack([jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(y_error)])
        )
        crossed = crossing & solved
        keep = keep | crossed
        next_t0 = jnp.where(crossed, t1, next_t0)
        next_t1 = jnp.where(crossed, t1 + size, next_t1)
        # What the controller remembers of its errors is of the steps it chose.
        state = jax.tree.map(lambda old, new: jnp.where(crossed, old, new), inner, state)
        size = jnp.where(crossing, size, next_t1 - next_t0)
        boundary, inside = self.step_times.next_boundary(next_t0)
        next_t1 = jnp.minimum(next_t1, boundary)
        return keep, next_t0, next_t1, made_jump, (state, inside, size), result


def _run_diffeqsolve(
    rhs: Callable,
    *,
    t0: float,
    t1: float,
    y0: jnp.ndarray,
    args,
    saveat: diffrax.SaveAt,
    rtol: float,
    atol,
    adjoint: diffrax.AbstractAdjoint | None = None,
    max_steps: int = 100_000,
    dtmax: float | None = None,
    event: diffrax.Event | None = None,
    progress_meter: diffrax.AbstractProgressMeter | None = None,
    solver: diffrax.AbstractSolver | None = None,
    factormax: float | None = None,
    order: int = 5,
):
    """Wrapper around the canonical Kvaerno + PIDController + adjoint setup.

    All reactors call this with their own ``rhs``. Adjusting the default
    solver, controller, or adjoint here changes behaviour for every reactor.

    ``solver`` overrides the default ``Kvaerno5`` integrator with any diffrax
    solver (``None`` keeps ``Kvaerno5``). A lower-order ESDIRK such as
    ``Kvaerno3`` does less implicit linear algebra per step (fewer stages), which
    can be faster on a large stiff system whose per-step cost is dominated by the
    Jacobian factorisation, at the cost of taking more (cheaper) steps. The
    *default* ``Kvaerno5`` is built with a **decoupled root finder** -- its
    per-stage Newton tolerance is 10x looser than the step tolerance (see the
    inline note), which makes each step cheaper at preserved accuracy; a
    user-supplied ``solver`` is used as-is.

    ``factormax`` caps the per-step growth factor of the ``PIDController`` (its
    own default is 10). A smaller cap (e.g. 3) damps the overshoot-then-reject
    oscillation that drives the step-rejection rate up on a stiff, forced system.
    ``None`` keeps the diffrax default.

    An ``rhs`` that is a :class:`SampledCallable` (an input interpolated
    between samples, :func:`sample_times`) has every step land on its samples,
    so that a feature between two of them cannot be stepped over. A solver of
    higher order than its cubic-Hermite dense output (``order=5``) also lands on
    the ``saveat`` times (:func:`landing_save_times`), so a saved value is held
    to ``rtol``.

    ``dtmax`` caps the integrator step size. It is ``None`` (uncapped) by
    default, which is fastest for plain forward solves. For *reverse-mode*
    differentiation of a stiff model it must be set. An L-stable solver may
    take steps far larger than the fastest reaction timescale and simply damp
    the unresolved fast modes in the primal (which stays accurate). The two AD
    modes then diverge: **forward mode** (``jax.jvp`` / ``jax.jacfwd``) stays
    finite at any step, losing only accuracy when the fast modes are
    unresolved; **reverse mode** (``jax.grad``, the discrete adjoint) returns
    **non-finite** values above a step-size threshold, an overflow in the
    backward accumulation governed by the per-step stiffness ``gamma*dt*||J||``
    (not by operator conditioning). Capping ``dtmax`` to a small multiple of
    the fastest reaction timescale bounds that product; the resulting reverse
    gradient is finite and matches both forward mode and finite differences.
    This is reverse-mode-specific and independent of the adjoint flavour. See
    the "Differentiating stiff models" discussion in CLAUDE.md.

    A right-hand side that is a :class:`SolveAugmentation` (a
    :class:`~aquakin.integrate.quadrature.Quadrature`) is set up as its state's
    own and then augmented: the saved rows carry its extra entries after the
    state's, and the state's steps are unchanged.

    The solve runs with ``throw=False``: a failed solve (out of steps, a
    collapsed step size) is returned, not raised inside the program, so **every
    caller must check** ``sol.result`` with :func:`check_solve_result` -- a
    compiled solve returns it beside its outputs and the caller checks it on the
    host. Raising inside the program would make JAX log the callback's
    traceback and Equinox's banner before the error.
    """
    # A right-hand side carrying more than the state (running integrals) is set
    # up as its state's alone, then augmented just before the solve.
    augmentation: SolveAugmentation | None = None
    state_rhs: Callable = rhs
    if isinstance(rhs, SolveAugmentation):
        augmentation, state_rhs = rhs, rhs.rhs
    # Build the solver + controller from the shared single-source-of-truth helpers
    # (the decoupled-Newton default solver and the PID controller) so this forward
    # path and the discrete-adjoint forward pass cannot drift in their per-step
    # configuration. A user-supplied ``solver`` is honoured verbatim here.
    built = build_implicit_solver(rtol, atol, order=order, solver=solver)
    # A solver of higher order than its dense output lands on the save times.
    state_rhs = landing_save_times(state_rhs, saveat, built)
    run_solver = differentiable_through_rejections(built)
    # The recorder takes the bare controller's steps; with the controller state
    # saved, ``solve_status(sol)`` tells a collapsed step size from a long
    # transient when the budget runs out.
    step_ts = sample_times(state_rhs)
    term, norm = diffrax.ODETerm(state_rhs), None
    if augmentation is not None:
        term, run_solver, y0, atol, norm = augmentation.augment(state_rhs, run_solver, y0, atol)
    controller = recording_step_controller(
        rtol, atol, factormax=factormax, dtmax=dtmax, step_ts=step_ts, norm=norm
    )
    sol = diffrax.diffeqsolve(
        term,
        run_solver,
        t0=t0,
        t1=t1,
        dt0=None,
        y0=y0,
        args=args,
        saveat=with_controller_state(saveat),
        stepsize_controller=controller,
        adjoint=adjoint if adjoint is not None else diffrax.RecursiveCheckpointAdjoint(),
        max_steps=max_steps,
        event=event,
        progress_meter=(
            progress_meter if progress_meter is not None else diffrax.NoProgressMeter()
        ),
        throw=False,
    )
    return with_switches_passed(sol, step_ts)


def jitted_span_solve(run: Callable) -> Callable:
    """Jit a solve whose time span and optional report grid are runtime arguments.

    The batch and biofilm reactors compile one solve per configuration and pass
    the span and ``t_eval`` at call time, so a solve to a new end time or onto a
    new grid of the same length reuses the compiled program. The two forms
    differ only in what is saved, so they share one body.

    Parameters
    ----------
    run : callable
        ``run(y0, params, condition_arrays, t0, t1, saveat)`` returning a
        ``diffrax.Solution``; it closes over the solver settings.

    Returns
    -------
    callable
        The jitted ``(y0, params, condition_arrays, t0, t1, t_eval=None)``,
        returning ``(ts, ys, status)``, the :class:`SolveStatus` for
        :func:`check_solve_result`. With ``t_eval=None`` only ``y(t1)`` is
        saved, otherwise the states at ``t_eval``; ``jax.jit`` traces each form
        once, since ``None`` and an array are different argument structures.
    """

    @jax.jit
    def _solve(y0, params, condition_arrays, t0, t1, t_eval=None):
        saveat = diffrax.SaveAt(t1=True) if t_eval is None else diffrax.SaveAt(ts=t_eval)
        sol = run(y0, params, condition_arrays, t0, t1, saveat)
        return sol.ts, sol.ys, solve_status(sol)

    return _solve


def make_chemistry_rhs(
    model: CompiledModel,
    params: jnp.ndarray,
    *,
    cond_fn: Callable[[jnp.ndarray], Mapping[str, jnp.ndarray]],
    rate_scale=None,
) -> Callable:
    """Build the canonical reaction right-hand side ``rhs(t, C, args)``.

    Hoists the (parameter-dependent) stoichiometry once, then returns
    ``dC/dt = rate_scale * dCdt(C, params, cond_fn(t))``. This is the **single
    source** for the reaction RHS: both the plain solve (:func:`solve_chemistry`)
    and the event-driven segmented solve build their RHS through here, so the two
    paths cannot drift (a change to how the RHS is assembled reaches both). The
    threaded ``args`` carries the live ``params`` for the rate constants while the
    stoichiometry is the hoisted constant.

    Parameters
    ----------
    model : CompiledModel
    params : jnp.ndarray
        Parameter vector; the stoichiometry is hoisted from it once.
    cond_fn : callable
        ``cond_fn(t)`` returning the condition arrays at independent value ``t``
        (a constant dict for batch/CFD; an interpolation for PFR/particle).
        A :class:`SampledCallable` makes the returned right-hand side one too,
        with the same sample times.
    rate_scale : optional
        ``None`` (identity) or a scalar multiplying the rate (e.g. ``1/velocity``
        for the steady-state PFR).
    """
    stoich = model.compute_stoich(params)

    def rhs(t, C, args):
        dC = model.dCdt(C, args, cond_fn(t), 0, stoich=stoich)
        return dC if rate_scale is None else dC * rate_scale

    # The right-hand side is sampled wherever its conditions are.
    if not isinstance(cond_fn, SampledCallable):
        return rhs
    return SampledCallable(
        rhs, cond_fn.step_ts, cond_fn.repeats, cond_fn.jumps, cond_fn.jump_rounding
    )


def solve_chemistry(
    model: CompiledModel,
    C0: jnp.ndarray,
    params: jnp.ndarray,
    *,
    cond_fn: Callable[[jnp.ndarray], Mapping[str, jnp.ndarray]],
    saveat: diffrax.SaveAt,
    t0,
    t1,
    rtol: float,
    atol,
    adjoint: diffrax.AbstractAdjoint | None = None,
    dtmax: float | None = None,
    max_steps: int = 100_000,
    rate_scale=None,
    order: int = 5,
    factormax: float | None = None,
    solver: diffrax.AbstractSolver | None = None,
):
    """The canonical chemistry sub-solve shared by every reactor.

    Hoists the (parameter-dependent) stoichiometry out of the per-step RHS ---
    so dynamic coefficients are evaluated once per solve, not per step --- builds
    the right-hand side ``dC/dt = rate_scale * dCdt(C, params, cond_fn(t))`` and
    runs the Kvaerno5 + ``PIDController`` solve via :func:`_run_diffeqsolve`.

    The reactors differ only in three traced-time choices, passed in here:

    - ``cond_fn(t)`` returns the condition arrays at independent-variable value
      ``t``. A batch / CFD cell passes a constant dict; a PFR or particle track
      passes an interpolation of its spatially / temporally varying fields.
    - ``rate_scale`` (``None`` = identity) multiplies the rate, e.g. ``1/velocity``
      for the steady-state PFR whose independent variable is axial position.
    - ``saveat`` / ``t0`` / ``t1`` select the output points and the span.
      A ``cond_fn`` interpolated between samples is a :class:`SampledCallable`
      (:func:`interpolated_conditions`), and every step lands on its samples.

    Returns the diffrax ``Solution``; callers read ``sol.ts`` / ``sol.ys`` (or
    ``sol.ys[-1]`` for a single-endpoint step), and must check ``sol.result``
    with :func:`check_solve_result` (see :func:`_run_diffeqsolve`).
    """
    rhs = make_chemistry_rhs(model, params, cond_fn=cond_fn, rate_scale=rate_scale)

    return _run_diffeqsolve(
        rhs,
        t0=t0,
        t1=t1,
        y0=C0,
        args=params,
        saveat=saveat,
        rtol=rtol,
        atol=atol,
        adjoint=adjoint,
        dtmax=dtmax,
        max_steps=max_steps,
        order=order,
        factormax=factormax,
        solver=solver,
    )


def interpolated_conditions(
    grid: jnp.ndarray, fields: Mapping[str, jnp.ndarray]
) -> SampledCallable:
    """The condition fields sampled on ``grid``, as ``cond_fn(t)`` for a solve.

    Linear interpolation between the samples (:func:`_interp_fields_to_scalar`),
    marked with the samples themselves so every step lands on them: a feature
    between two samples (a particle passing a UV lamp, a lamp bank one PFR grid
    node wide) can then not be stepped over.

    Parameters
    ----------
    grid : jnp.ndarray
        Ascending sample times (or positions), shape ``(n,)``.
    fields : mapping of str to jnp.ndarray
        Each field's samples, shape ``(n,)``.

    Returns
    -------
    SampledCallable
        ``cond_fn(t)``, returning shape-``(1,)`` condition arrays.
    """
    return SampledCallable(lambda t: _interp_fields_to_scalar(t, grid, fields), grid)


def _interp_fields_to_scalar(
    t: jnp.ndarray,
    t_grid: jnp.ndarray,
    fields: Mapping[str, jnp.ndarray],
) -> dict[str, jnp.ndarray]:
    """Linearly interpolate every field to a single-location array at ``t``.

    Returns a fresh dict whose values are shape-``(1,)`` arrays. Reactors
    pair this with ``loc_idx=0`` to satisfy the canonical rate-callable
    signature.
    """
    return {name: jnp.asarray([jnp.interp(t, t_grid, arr)]) for name, arr in fields.items()}
