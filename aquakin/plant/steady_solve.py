"""The steady state of a :class:`~aquakin.plant.plant.Plant`.

:func:`steady_state` finds the plant's operating point by pseudo-transient
continuation (the PTC kernel in :mod:`aquakin.integrate.steady`), falling back
on a forward integration, natural-parameter continuation and pseudo-arclength
continuation when it does not converge; :func:`run_to_steady_state` integrates
the dynamic solve forward until a convergence event fires. The fallback ladder,
the forward-integration result and the norm-test diagnostics they share live
here too.

Every function takes the plant as its first argument and is bound onto
:class:`Plant` as a method (see ``plant.py``), so ``plant.steady_state(...)``
is unchanged. The first argument keeps the name ``self`` because these are the
plant's methods, as in :mod:`aquakin.plant.dynamic_solve`.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import diffrax
import jax
import jax.numpy as jnp

from aquakin.core.tolerance import default_atol
from aquakin.core.tracing import is_traced, outside_trace
from aquakin.integrate._common import IntegratorConfig, atol_cache_key, friendly_solve_errors
from aquakin.integrate._solver import (
    StepBudgetError,
    check_solve_result,
    saved_steps,
    solve_status,
)
from aquakin.integrate.checks import CheckFinding
from aquakin.integrate.day_tolerance import PerDay, rate_on_clock
from aquakin.integrate.seam import _run_diffeqsolve
from aquakin.integrate.steady import root_growth_rate, steady_scale_floor
from aquakin.plant.clock_defaults import Days, time_on_clock
from aquakin.plant.concrete import is_concrete
from aquakin.plant.design_flow import warn_far_from_design_flow
from aquakin.plant.dynamic_solve import check_start_finite
from aquakin.plant.influent import warn_if_outside_records
from aquakin.plant.results import (
    SteadyPoint,
    SteadyStateResult,
)
from aquakin.plant.state_checks import check_returned_state, check_solve_start
from aquakin.plant.steady_check import check_found_state, rates_at
from aquakin.plant.washed_out import warn_washed_out
from aquakin.utils.user_frames import USER_CALL_SKIP

#: How far past ``ss_rtol`` a single state's scaled residual may sit before a
#: ``criterion="norm"`` convergence is reported as misleading (see
#: :meth:`Plant._warn_if_norm_test_overstates`). Calibrated on BSM1, whose
#: norm-converged scaled residual is ~4x ``ss_rtol`` with either clarifier --
#: two orders of magnitude inside this threshold, so an ordinary converged
#: plant never trips it.
NORM_RESIDUAL_WARN_FACTOR = 100.0

#: The integrator :meth:`Plant.solve` runs by default, whose ``order`` and
#: ``factormax`` the forward fallback (:func:`_steady_forward_frozen`) uses too.
_DEFAULT_INTEGRATOR = IntegratorConfig()

#: How long a forward run to a steady state may take to settle, on any clock: the default
#: ``max_time`` of :func:`run_to_steady_state`, of the forward fallback of
#: :func:`steady_state` and of its check for a lost organism.
FORWARD_RUN_TIME = Days(1000)

#: The scaled residual at which a state counts as steady, on any clock: the default ``tol`` of
#: :func:`steady_state`, :func:`run_to_steady_state` and the forward fallback.
STEADY_TOL = PerDay(1e-6)

#: The default ``ss_rtol`` and ``ss_atol`` of the ``criterion="norm"`` test, on any clock.
STEADY_NORM_TOL = PerDay(1e-3)


def run_to_steady_state(
    self,
    params: jnp.ndarray | None = None,
    y0: jnp.ndarray | None = None,
    *,
    max_time: float = FORWARD_RUN_TIME,
    ss_rtol: float = STEADY_NORM_TOL,
    ss_atol: float = STEADY_NORM_TOL,
    rtol: float = 1e-6,
    atol: float | jnp.ndarray | None = None,
    atol_factor: float = 1e-6,
    max_steps: int = 500_000,
    criterion: str = "scaled_residual",
    tol: float = STEADY_TOL,
    scale_floor: float | jnp.ndarray | None = None,
    check: bool = True,
) -> SteadyStateResult:
    """Integrate forward until the plant settles to steady state.

    A single continuous adaptive solve that **terminates itself** once the
    dynamics have died out, by a stopping event evaluated on the vector field
    ``F = dy/dt`` at every step. There is no fixed horizon to guess and no
    chunked re-integration: ``max_time`` is only a safety cap, reached only if
    the plant has *not* settled (then ``converged`` is ``False``).

    Two stopping criteria are available (``criterion``):

    - ``"scaled_residual"`` (default): stop once the per-state scaled residual
      ``max_i |F_i| / max(|y_i|, scale_floor_i)`` is at most ``tol``. This is
      the criterion :meth:`steady_state` converges on, with the same default
      ``tol`` and ``scale_floor``, so a forward and an algebraic steady state
      are held to the same test. Every state is held to its own size, so a
      slow state cannot stop the solve early by hiding behind large ones.
    - ``"norm"``: diffrax's steady-state event, ``||F|| <= ss_atol +
      ss_rtol*||y||``, with ``ss_rtol`` / ``ss_atol``. It stops much sooner,
      but a test on the rate does not bound the distance to steady state: a
      mode decaying with time constant ``tau`` is still about
      ``tau * |F_i| / |y_i|`` of its size away when the solve stops, and the
      norm lets every state move by ``ss_rtol`` of the *whole* state's norm.
      On BSM1 (``tau`` about 9 d in the tanks' particulates) it stops at day
      36 with the effluent ammonia 5% above its steady value.

    Either way the result reports the returned state's scaled residual in
    ``residual`` (computed with ``scale_floor``), so the two methods can be
    compared on one measure.

    .. warning::

       The norm test holds every state to a tolerance set by *all* of them,
       so a large and structurally constant block of states loosens it for
       everything else. An IFAS/MBBR tank is the case to watch: its attached
       biomass is held fixed, so it adds ``n_layers * density`` to ``||y||``
       while contributing nothing to ``||dy/dt||``, and the solve can stop
       with the tank's bulk still moving -- reported as converged. With
       ``criterion="norm"``, a ``RuntimeWarning`` naming the offending state
       is raised when the returned state's scaled residual exceeds
       ``NORM_RESIDUAL_WARN_FACTOR * ss_rtol``.

    The absolute tolerance for the underlying solve defaults to a
    per-component noise floor scaled off the operating magnitudes
    (``atol_i = atol_factor * max(|y0_i|, |default_i|)``, with a small global
    floor) -- the SUNDIALS/Hairer "vector atol" recommendation for states
    spanning many orders of magnitude -- so the engineer does not hand-tune
    tolerances for a g/m³ plant.

    Parameters
    ----------
    params : jnp.ndarray, optional
        Plant parameters (defaults to :meth:`default_parameters`).
    y0 : jnp.ndarray, optional
        Initial state / warm start (defaults to :meth:`initial_state`). A
        healthy warm start reaches steady state far faster than a cold start.
    max_time : float
        Safety cap on integration time, in the plant's own time unit
        (``Plant(time_unit=...)``): 48 is two days on an hour clock. The default is
        1000 days on every clock. A plant on a faster clock that uses ``max_steps``
        before that, such as a contactor whose feed keeps cycling, is run to 1000
        of its time units instead, with a warning, and is not converged.
    ss_rtol, ss_atol : float
        Tolerances of the ``criterion="norm"`` test on ``||dstate/dt||``, per the
        plant's time unit; the defaults are 1e-3 per day on every clock. Ignored for
        ``"scaled_residual"``.
    rtol : float
        Relative tolerance of the underlying integrator.
    atol : float or jnp.ndarray, optional
        Absolute tolerance of the integrator. ``None`` (default) auto-scales
        per component (see above); pass a value to override.
    atol_factor : float
        Scale factor for the auto per-component ``atol``.
    max_steps : int
        Maximum integrator steps.
    criterion : {"scaled_residual", "norm"}
        Stopping test (see above). Default ``"scaled_residual"``.
    tol : float
        Tolerance on the scaled residual for ``criterion="scaled_residual"``,
        as in :meth:`steady_state`: per the plant's time unit, 1e-6 per day on every
        clock by default. Ignored for ``"norm"``.
    scale_floor : float or array, optional
        Floor on ``|y|`` in the scaled residual, as in :meth:`steady_state`.
        Default ``None`` uses the per-state floor :meth:`steady_state`
        describes. Used for the stopping test with ``criterion="scaled_residual"``
        and, with either criterion, for the reported ``residual``.
    check : bool
        Check the state the run stopped at, as :meth:`steady_state` does
        (:mod:`aquakin.integrate.steady_check`): one that a small disturbance would leave, or
        that would still move by more than 1 %, is not ``converged``, whatever the stopping test
        said. The first check of a plant compiles its Jacobian (seconds). ``False`` skips
        it. Default ``True``.

    Returns
    -------
    SteadyStateResult
        ``state`` (the operating point), ``converged``, ``time``, the
        underlying ``solution``, ``residual`` (the scaled residual of
        ``state``) and ``check``. With ``criterion="scaled_residual"``, ``converged`` means
        ``residual <= tol``; with ``"norm"``, that the event fired before
        ``max_time``; with either, that the state did not fail its check.

    Raises
    ------
    ValueError
        If ``criterion`` is not ``"norm"`` or ``"scaled_residual"``.
    StepBudgetError
        If the run uses ``max_steps`` before a ``max_time`` you pass, or before 1000 of
        the plant's time units with the default.

    Warns
    -----
    RuntimeWarning
        Where the default limit was not reached within ``max_steps`` (see ``max_time``),
        and where a state that met the norm test still changes fast.
    CheckWarning
        When the state failed its check, unless the warning above has said so.

    Examples
    --------
    >>> ss = plant.run_to_steady_state(params, y0=warm)
    >>> ss.converged and ss.residual <= 1e-6
    True
    >>> snh = plant.states_by_unit(ss.state)["tank5"][asm1.species_index["SNH"]]

    A tighter tolerance and an absolute floor:

    >>> fwd = plant.run_to_steady_state(params, y0=warm, tol=1e-8, scale_floor=1e-6)
    >>> fwd.residual <= 1e-8
    True
    """
    self._build_state_layout()
    y0 = self.initial_state() if y0 is None else jnp.asarray(y0)
    tol, ss_rtol, ss_atol = (rate_on_clock(r, self.time_unit) for r in (tol, ss_rtol, ss_atol))
    if atol is None:
        atol = self._default_atol(y0, atol_factor=atol_factor)
    event, floor = self._steady_forward_event(
        y0,
        criterion=criterion,
        ss_rtol=ss_rtol,
        ss_atol=ss_atol,
        tol=tol,
        scale_floor=scale_floor,
    )

    def run(limit):
        return self.solve(
            t_span=(0.0, limit),
            params=params,
            y0=y0,
            rtol=rtol,
            atol=atol,
            event=event,
            integrator=IntegratorConfig(max_steps=max_steps),
        )

    sol, max_time = _run_within_steps(run, max_time, self.time_unit, max_steps)
    t_final = float(sol.t[-1])
    state = sol.state[-1]
    result = self._steady_forward_result(
        state,
        self.derivative(state, params, t=t_final),
        t_final,
        max_time=max_time,
        criterion=criterion,
        tol=tol,
        floor=floor,
        ss_rtol=ss_rtol,
        solution=sol,
    )
    if check:
        check_found_state(
            self._solution_plant(),
            result,
            y0,
            (sol.params, t_final, None),
            _clamped_states(self, int(y0.size), True),
            said=criterion == "norm" and _norm_test_overstates(result.residual, ss_rtol),
            remedy='Hold the run to a tighter test (criterion="scaled_residual", the default, '
            "and a smaller tol=), or run on from the state with solve().",
        )
    check_returned_state(self, state, sol.params, t_final, 2, minerals=False)
    return result


def _run_within_steps(run, max_time, time_unit, max_steps):
    """``run(limit)`` to ``max_time`` on the clock ``time_unit``, and the limit it ran to.

    The default limit is 1000 days on every clock, which on a fast clock can be far longer
    than the plant's own time scale: a contactor of ten minutes whose feed keeps cycling never
    settles, and spends its steps within days. It has not settled, which is an answer and not a
    failure, so the run is made again to the same number of time units (1000 s for 1000 days),
    for a state to return, with a warning. The error stands where the limit is the caller's,
    where the clock is days, and where the steps do not last that far either.
    """
    limit = float(time_on_clock(max_time, time_unit))
    short = float(max_time)
    try:
        return run(limit), limit
    except StepBudgetError:
        if not isinstance(max_time, Days) or short >= limit:
            raise
    result = run(short)
    warnings.warn(
        f"The forward run to a steady state used its max_steps={max_steps} steps before the "
        f"default limit of {short:g} days, without settling. The plant may never settle, as "
        "where its feed keeps changing, or it may settle after many short steps. The state "
        f"returned is not a steady one (converged=False): it is that at {short:g} {time_unit}. "
        "To run to a time of your own, pass max_time=, in the plant's time unit.",
        RuntimeWarning,
        stacklevel=2,
        skip_file_prefixes=USER_CALL_SKIP,
    )
    return result, short


def _concrete_diagnostics(res) -> tuple[bool, int, float] | None:
    """``(converged, iterations, residual)`` of a PTC result as Python values,
    or ``None`` under an outer ``jit`` / ``grad`` trace, where they are traced
    and ``bool(...)`` raises."""
    try:
        return bool(res.converged), int(res.iterations), float(res.residual)
    except jax.errors.ConcretizationTypeError:
        return None


def _norm_test_overstates(residual, ss_rtol) -> bool:
    """Whether a state that met the norm test still changes far faster than it implies."""
    return bool(residual > NORM_RESIDUAL_WARN_FACTOR * float(ss_rtol))


def _warn_if_norm_test_overstates(self, state, F, floor, residual, ss_rtol) -> None:
    """Warn when the norm steady-state test accepts a state that is not steady.

    The norm test compares ``||dy/dt||`` against ``ss_atol + ss_rtol*||y||``,
    so every state inflates the tolerance that every *other* state is held
    to. A unit carrying a large, structurally constant inventory breaks it:
    an IFAS/MBBR tank's attached biomass is held fixed, so its layer rates
    are zeroed and it contributes ``n_layers * density`` to ``||y||`` while
    never contributing to ``||dy/dt||``. It loosens the test without ever
    being tested by it, and the solve stops with the bulk still moving --
    reported as converged.

    The componentwise scaled residual is already computed for the result, so
    the inconsistency is free to detect: if some state is changing by far
    more than ``ss_rtol`` of its own size per unit time, the norm test's
    verdict does not mean what it appears to. A measured healthy plant sits
    a couple of orders of magnitude inside this threshold, so it does not
    fire on an ordinary converged solve.
    """
    if not _norm_test_overstates(residual, ss_rtol):
        return
    scaled = jnp.abs(F) / jnp.maximum(jnp.abs(state), floor)
    where = self._describe_state_index(int(jnp.argmax(scaled)))
    warnings.warn(
        f"run_to_steady_state's norm test reported convergence, but {where} is still changing "
        f"by {residual:.3g} of its own value per unit time -- {residual / float(ss_rtol):.0f}x "
        f"the ss_rtol={ss_rtol:g} the norm test implies. The norm test compares "
        f"||dy/dt|| with ss_atol + ss_rtol*||y||, so a large and structurally constant "
        f"block of states (an IFAS/MBBR tank's held-fixed attached biomass, for example) "
        f"inflates the tolerance for everything else. Re-run with "
        f'criterion="scaled_residual" to hold every state to its own size.',
        RuntimeWarning,
        stacklevel=3,
    )


def _describe_state_index(self, index: int) -> str:
    """Name a flat state index as ``"unit.entry"``, falling back to the index."""
    try:
        for unit, entries in self._named_positions().items():
            for name, position in entries.items():
                if position == index:
                    return f"{unit}.{name}"
    except Exception:  # pragma: no cover - naming must never break a solve
        pass
    return f"state[{index}]"


def _steady_forward_event(self, y0, *, criterion, ss_rtol, ss_atol, tol, scale_floor):
    """The stopping event and ``|y|`` floor of a forward steady-state solve.

    Shared by :meth:`run_to_steady_state` and :meth:`_steady_forward_frozen`
    so both stop on the same test. ``criterion="norm"`` is diffrax's
    steady-state event (``ss_rtol`` / ``ss_atol``); ``"scaled_residual"``
    stops once the scaled residual with floor ``scale_floor`` is at most
    ``tol``. Returns ``(event, floor)``.
    """
    from aquakin.integrate.steady import scaled_residual_event

    if criterion not in ("norm", "scaled_residual"):
        raise ValueError(f"criterion must be 'norm' or 'scaled_residual'; got {criterion!r}.")
    floor = self._steady_scale_floor(y0, scale_floor)
    if criterion == "norm":
        event = diffrax.Event(diffrax.steady_state_event(rtol=ss_rtol, atol=ss_atol))
    else:
        event = diffrax.Event(scaled_residual_event(tol, floor))
    return event, floor


def _steady_forward_result(
    self, state, F, t_final, *, max_time, criterion, tol, floor, ss_rtol, solution=None
) -> SteadyStateResult:
    """Package a forward steady-state solve, with its scaled ``residual``.

    ``F`` is the vector field at the final ``state``. With
    ``criterion="norm"``, ``converged`` means the event fired before
    ``max_time``; with ``"scaled_residual"``, that the residual is at most
    ``tol``.
    """
    from aquakin.integrate.steady import scaled_resnorm

    residual = float(scaled_resnorm(F, state, floor))
    if criterion == "norm":
        converged = bool(t_final < float(max_time))
        if converged:
            self._warn_if_norm_test_overstates(state, F, floor, residual, ss_rtol)
    else:
        converged = bool(residual <= tol)
    return SteadyStateResult(
        state=state,
        converged=converged,
        time=t_final,
        solution=solution,
        method="forward",
        residual=residual,
    )


def _steady_scale_floor(self, y0: jnp.ndarray, scale_floor):
    """The ``|y|`` floor of the steady-state scaling.

    ``scale_floor`` when given (scalar or per-state array). Otherwise each
    state is scaled by its own warm-start magnitude, floored at
    ``STEADY_FLOOR_FRAC`` (:func:`~aquakin.integrate.steady.steady_scale_floor`)
    times the largest warm-start magnitude of its unit:
    ``max(|y0_i|, STEADY_FLOOR_FRAC * max_{j in unit(i)} |y0_j|)``, the
    near-zero floor the integrators' absolute tolerance uses
    (:func:`aquakin.core.tolerance.default_atol`), taken per unit so that each
    unit's floor is in that unit's own units (a digester's kg/m3 beside an
    aeration tank's g/m3). A state outside every unit (a plant-level
    temperature block) keeps the system-wide floor. The floor sets the size
    a state's step error and its rate are measured against, so a state that
    starts at zero is held to neither far below what its unit can resolve.
    Shared by
    :meth:`steady_state` and :meth:`run_to_steady_state` so the two use the
    same criterion.

    A fixed absolute floor is in no particular units: it is far too large for a
    gas fraction or dissolved hydrogen, and far too small for a pool that starts
    empty beside thousands of g/m3.

    Parameters
    ----------
    y0 : jnp.ndarray
        The warm start, shape ``(total_state_size,)``.
    scale_floor : float or jnp.ndarray or None
        An explicit floor (scalar or per-state), or ``None`` for the default.

    Returns
    -------
    float or jnp.ndarray
        The floor, per state unless an explicit scalar was given.
    """
    if scale_floor is not None:
        return scale_floor
    y0 = jnp.asarray(y0)
    floor = steady_scale_floor(y0)
    for index in self.states_by_unit(jnp.arange(y0.size)).values():
        if index.size:
            floor = floor.at[index].set(steady_scale_floor(y0[index]))
    return floor


def _clamped_states(self, n_states: int, nonneg: bool) -> bool | tuple[bool, ...]:
    """The ``nonneg`` the PTC kernel takes: which states it clamps to ``>= 0``.

    ``False`` when ``nonneg`` is off. Otherwise every state but those a
    unit's declared layout marks signed (a PI
    controller's integral, which at steady state is negative whenever the loop
    needs less than its offset): ``True`` when there are none, else a tuple of
    one bool per state. A tuple is hashable and fixed by the plant's structure,
    so the compiled-solve caches, scoped to that structure, stay correct.

    Parameters
    ----------
    n_states : int
        The flat state size.
    nonneg : bool
        The caller's ``nonneg``.

    Returns
    -------
    bool or tuple of bool
    """
    if not nonneg:
        return False
    mask = [True] * n_states
    for name in self._unit_order:
        layout = self.units[name].state_layout()
        start, _ = self._state_layout[name]  # static ints: traces under jit
        signed = set(layout.signed)
        for offset, state in enumerate(layout.names):
            if state in signed:
                mask[start + offset] = False
    return True if all(mask) else tuple(mask)


def _steady_continuation_fallback(
    self,
    rhs,
    params,
    y0,
    scale_floor,
    continuation_from,
    continuation_kwargs,
    *,
    dt0,
    dt_max,
    growth_cap,
    max_iter,
    tol,
    nonneg,
    influent_time,
):
    """Continuation fallback for a non-converged direct PTC solve.

    Reach the steady state at ``params`` by deforming from the known solution
    ``continuation_from = (params_known, y_known)`` -- predictor-corrector with
    the same PTC as the corrector -- for a parameter set whose direct warm
    start is out of basin. Returns a converged :class:`SteadyStateResult`, or
    ``None`` if continuation is not configured or did not reach the target (a
    fold the natural-parameter path cannot turn, left to the forward backstop /
    a future pseudo-arclength layer). The jitted kernels are cached per
    settings and ``scale_floor`` values, so a screen over many targets from one
    known point compiles once.
    """
    if continuation_from is None:
        return None
    from aquakin.integrate.steady import continuation_solve, make_continuation_kernels

    pk, yk = continuation_from
    pk = self._coerce_params(pk)
    yk = jnp.asarray(yk)
    # The kernels close over ``scale_floor``, so its values are in the key.
    ckey = (
        float(dt0),
        float(dt_max),
        float(growth_cap),
        int(max_iter),
        float(tol),
        bool(nonneg),
        float(influent_time),
        atol_cache_key(scale_floor),
    )
    cache = self._solve_cache.continuation_kernels
    kernels = cache.get(ckey)
    if kernels is None:
        ptc_kw = dict(
            dt0=dt0,
            dt_max=dt_max,
            growth_cap=growth_cap,
            max_iter=max_iter,
            tol=tol,
            scale_floor=jnp.asarray(scale_floor),
            nonneg=nonneg,
        )
        kernels = make_continuation_kernels(rhs, None, ptc_kw)
        cache[ckey] = kernels
    cres = continuation_solve(rhs, pk, yk, params, kernels=kernels, **(continuation_kwargs or {}))
    if bool(cres.converged):
        return SteadyStateResult(
            state=cres.state,
            converged=True,
            method="continuation",
            iterations=int(cres.corrector_iterations),
            residual=float(cres.residual),
        )
    return None


def _steady_arclength_fallback(
    self,
    rhs,
    params,
    scale_floor,
    continuation_from,
    *,
    tol,
    nonneg,
    influent_time,
    arclength_kwargs=None,
):
    """Pseudo-arclength fallback: track the steady-state branch to a far target.

    Reaches operating points behind a near-singular ``dF/dy`` (where PTC and
    natural-parameter continuation overshoot -- the augmented arclength operator
    does not invert it), AND classifies existence: it detects when the operating
    branch **folds before the target** (a saddle-node bifurcation -- the
    operating point is past the survival limit, e.g. digester washout, so it
    does not exist there). Returns a converged result (``method="arclength"``,
    ``operating_point_exists=True``), a past-fold result (``method="past_fold"``,
    ``operating_point_exists=False`` -- a screen should *exclude* it), or
    ``None`` if inconclusive (the caller falls through to the forward backstop), as
    where the branch leads to an unstable state at the target: from a washed-out known
    point it leads to the washed-out state, which the plant leaves there.
    Kernels are cached per settings and per value of the scales they close
    over (the known-solution-derived ``scale`` and ``scale_floor``), so a sweep
    from one known point compiles once and a different known point compiles
    its own.
    """
    if continuation_from is None:
        return None
    from aquakin.integrate.steady import arclength_continuation_solve, make_arclength_kernels

    pk, yk = continuation_from
    pk = self._coerce_params(pk)
    yk = jnp.asarray(yk)
    scale = jnp.maximum(jnp.abs(yk), 1e-3)
    ptc_kw = dict(scale_floor=jnp.asarray(scale_floor), tol=tol, nonneg=nonneg)
    # The kernels close over ``scale`` (from the known point) and
    # ``scale_floor``, so their values are in the key.
    ckey = (
        float(tol),
        bool(nonneg),
        float(influent_time),
        atol_cache_key(scale),
        atol_cache_key(scale_floor),
    )
    cache = self._solve_cache.arclength_kernels
    kernels = cache.get(ckey)
    if kernels is None:
        kernels = make_arclength_kernels(rhs, scale, ptc_kw)
        cache[ckey] = kernels
    res = arclength_continuation_solve(
        rhs,
        pk,
        yk,
        params,
        kernels=kernels,
        scale=scale,
        ptc_kwargs=ptc_kw,
        **(arclength_kwargs or {}),
    )
    if res.status == "converged":
        if _growth_at(self, rhs, params, res.state, yk, scale_floor) > tol:
            return None
        return SteadyStateResult(
            state=res.state,
            converged=True,
            method="arclength",
            iterations=int(res.corrector_iterations),
            residual=float(res.residual),
            operating_point_exists=True,
        )
    if res.status == "past_fold":
        return SteadyStateResult(
            state=res.state,
            converged=False,
            method="past_fold",
            iterations=int(res.corrector_iterations),
            residual=float(res.residual),
            operating_point_exists=False,
        )
    return None


def _steady_fallback_ladder(
    self,
    rhs,
    params,
    y0,
    scale_floor,
    *,
    continuation_from,
    continuation_kwargs,
    arclength,
    arclength_kwargs,
    fallback,
    fallback_kwargs,
    dt0,
    dt_max,
    growth_cap,
    max_iter,
    tol,
    nonneg,
    influent_time,
    design=None,
):
    """Escalation ladder for a non-converged direct PTC steady solve.

    Tries, in order, natural-parameter continuation, pseudo-arclength
    continuation, then a forward integration to steady state, returning the
    first that converges (a :class:`SteadyStateResult`) or ``None`` if none is
    configured or reaches the target (the caller then keeps the non-converged
    PTC result). Both non-converged :meth:`steady_state` branches -- the cached
    concrete solve and the traced ``solve_steady_state`` path -- run this one
    ladder rather than spelling it out apiece.

    With ``design`` overrides, ``rhs`` takes ``theta = (params, design)``. The
    continuation rungs deform in the parameter vector alone, so they are
    skipped (with a ``UserWarning`` when ``continuation_from`` was given, so an
    explicit request is not dropped silently). The forward rung integrates
    ``rhs`` itself either way (see :meth:`_steady_forward_frozen`), so it
    seeks the root PTC was seeking: the influent frozen at ``influent_time``,
    with any overrides applied.
    """
    forward = dict(design=design, tol=tol, nonneg=nonneg, fallback_kwargs=fallback_kwargs)
    if design is not None:
        if continuation_from is not None:
            skipped = "continuation_from and arclength" if arclength else "continuation_from"
            warnings.warn(
                f"steady_state(design=...): the PTC solve did not converge and the "
                f"requested {skipped} fallback is not supported with design "
                "overrides, so it was skipped. Fold the design into the plant (or "
                "solve without design=) to continue from a known steady state.",
                UserWarning,
                stacklevel=3,
            )
        if not fallback:
            return None
        return _forward_rung(self, rhs, params, y0, scale_floor, **forward)
    alt = self._steady_continuation_fallback(
        rhs,
        params,
        y0,
        scale_floor,
        continuation_from,
        continuation_kwargs,
        dt0=dt0,
        dt_max=dt_max,
        growth_cap=growth_cap,
        max_iter=max_iter,
        tol=tol,
        nonneg=nonneg,
        influent_time=influent_time,
    )
    if alt is not None:
        return alt
    if arclength:
        arc = self._steady_arclength_fallback(
            rhs,
            params,
            scale_floor,
            continuation_from,
            tol=tol,
            nonneg=nonneg,
            influent_time=influent_time,
            arclength_kwargs=arclength_kwargs,
        )
        if arc is not None:
            return arc
    if fallback:
        return _forward_rung(self, rhs, params, y0, scale_floor, **forward)
    return None


def _forward_rung(
    self, rhs, params, y0, scale_floor, *, design, tol, nonneg, fallback_kwargs
) -> SteadyStateResult:
    """:func:`_forward_fallback` for :func:`_steady_fallback_ladder`, whose answer the next
    search of a sweep may start from.

    The run's error leaves a population that washed out at a value within its tolerance of
    zero, on either side of it, and a search that starts below zero sets it to exactly zero.
    So the answer keeps a trace of each population ``y0`` held
    (:func:`~aquakin.integrate.steady.keep_traces`), as a search's does. A state where none
    is lost is returned as the run left it.
    """
    from aquakin.integrate.steady import keep_traces, nonneg_mask, scaled_resnorm

    run = _forward_fallback(self, rhs, params, y0, design, tol, scale_floor, fallback_kwargs)
    test = {"tol": tol, "scale_floor": scale_floor} | (fallback_kwargs or {})
    floor = jnp.asarray(self._steady_scale_floor(y0, test["scale_floor"]))
    mask = nonneg_mask(nonneg, int(y0.size))

    def kept(y, theta, start, floor_):
        return keep_traces(y, start, lambda v: rhs(v, theta), floor_, mask)

    if isinstance(rhs, _FrozenRhs):
        key = ("traces", rhs, bool(nonneg))
        kept = self._solve_cache.built("steady_jit", key, partial(jax.jit, kept))
    theta = params if design is None else (params, design)
    state = kept(run.state, theta, y0, floor)
    if bool(jnp.any(state != run.state)):
        run.state = state
        run.residual = float(scaled_resnorm(rhs(state, theta), state, floor))
        run.converged = bool(run.converged and run.residual <= test["tol"])
    return run


def _forward_fallback(self, rhs, params, y0, design, tol, scale_floor, fallback_kwargs):
    """The forward-integration rung of :func:`_steady_fallback_ladder`.

    Integrates the steady-state ``rhs`` (influent frozen at ``influent_time``,
    with any ``design`` overrides) forward with :meth:`_steady_forward_frozen`,
    holding the run to the caller's
    :meth:`steady_state` test: ``criterion="scaled_residual"`` with its
    ``tol`` and ``scale_floor``, unless ``fallback_kwargs`` overrides them.

    ``converged`` is reported only when the returned scaled residual is at most
    the effective ``tol``, so a run stopped by an overriding ``criterion="norm"``
    above that tolerance is not reported as converged. The result carries
    ``method="ptc->forward"``.

    A run that stops at an unstable state, or ends at one after time enough to leave it (its
    error tolerance lost the trace that grows), is taken past it (:func:`_run_past_unstable`).
    """
    kwargs = {"criterion": "scaled_residual", "tol": tol, "scale_floor": scale_floor}
    kwargs.update(fallback_kwargs or {})
    theta = params if design is None else (params, design)
    fb = self._steady_forward_frozen(rhs, theta, y0, **kwargs)
    growth = _growth_at(self, rhs, theta, fb.state, y0, scale_floor)
    if growth > kwargs["tol"] and (fb.converged or growth * fb.time >= _FULL_GROWTH):
        fb = _run_past_unstable(self, rhs, theta, y0, growth, kwargs)
    fb.converged = bool(fb.converged and fb.residual <= kwargs["tol"])
    fb.method = "ptc->forward"
    return fb


#: Growth times time after which a mode at the rounding error of a state has its size
#: (``-log(eps)`` for float64).
_FULL_GROWTH = 36.0


def _growth_at(self, rhs, theta, state, start, scale_floor) -> float:
    """:func:`~aquakin.integrate.steady.root_growth_rate` of ``rhs`` at a run's end ``state``.

    A trace that the run's error tolerance took to zero or just below it, where a rate no
    longer depends on it, is judged at a positive value: ``start`` held it.
    """

    def growth(y, theta_, start_, floor_):
        lost = (jnp.abs(y) <= floor_) & (y <= 0.0) & (start_ > 0.0)
        y = jnp.where(lost, jnp.minimum(start_, floor_), y)
        if isinstance(rhs, _FrozenRhs):
            _, J = rates_at(self, y, theta_, rhs.influent_time)
        else:
            J = jax.jacfwd(lambda v: rhs(v, theta_))(y)
        return root_growth_rate(J, y, floor_, start=start_)

    return float(growth(state, theta, jnp.asarray(start), jnp.asarray(scale_floor)))


def _run_past_unstable(self, rhs, theta, y0, growth, kwargs) -> SteadyStateResult:
    """The forward run from ``y0`` to a steady state beyond an unstable one.

    Near an unstable steady state every rate is small, so the run's stopping test is
    met although the plant leaves it: from a plant whose nitrifiers washed out down to
    a trace, they grow back over months once the conditions allow it. The plant is first
    run for the time in which a trace at rounding error grows to full size at the rate
    ``growth`` (at most ``max_time``) without a stopping test, holding traces to their
    own size, since long steps would lose them; then on to its steady state.
    """
    max_time = float(time_on_clock(kwargs.get("max_time", FORWARD_RUN_TIME), self.time_unit))
    atol = default_atol(y0, atol_factor=1e-3, floor_frac=float(jnp.finfo(y0.dtype).eps))
    # A scaled residual is never negative, so this run does not stop early.
    # The time is rounded up to a power of 2: a run is compiled for its length.
    away = 2.0 ** math.ceil(math.log2(_FULL_GROWTH / growth))
    held = {"max_time": min(away, max_time), "atol": atol}
    leave = kwargs | held | {"tol": -1.0, "criterion": "scaled_residual"}
    left = self._steady_forward_frozen(rhs, theta, y0, **leave)
    result = self._steady_forward_frozen(rhs, theta, left.state, **kwargs)
    result.time += left.time
    return result


def _steady_forward_frozen(
    self,
    rhs,
    theta,
    y0,
    *,
    max_time: float = FORWARD_RUN_TIME,
    ss_rtol: float = STEADY_NORM_TOL,
    ss_atol: float = STEADY_NORM_TOL,
    rtol: float = 1e-6,
    atol: float | jnp.ndarray | None = None,
    atol_factor: float = 1e-6,
    max_steps: int = 500_000,
    criterion: str = "scaled_residual",
    tol: float = STEADY_TOL,
    scale_floor: float | jnp.ndarray | None = None,
) -> SteadyStateResult:
    """Forward-integration steady state of the frozen-influent ``rhs``.

    The forward fallback of :meth:`steady_state`, with or without ``design``
    overrides. :meth:`run_to_steady_state` integrates the recorded influent,
    which may vary in time and cannot carry the overrides; this integrates the
    autonomous ``rhs(y, theta)`` whose root PTC was seeking (influent frozen at
    ``influent_time``, overrides applied) until the stopping event fires, with
    :meth:`solve`'s default integrator (``IntegratorConfig()``'s ``order`` and
    ``factormax``). Takes every keyword argument of
    :meth:`run_to_steady_state` except ``params`` (carried in ``theta``) and
    ``y0`` (positional here), with the same meaning, stopping test and
    ``residual``.

    Parameters
    ----------
    rhs : callable
        ``rhs(y, theta) -> dy/dt``.
    theta : jnp.ndarray or tuple
        The parameter vector, or ``(params, design)`` with design overrides.
    y0 : jnp.ndarray
        Initial state.
    max_time, ss_rtol, ss_atol, rtol, atol, atol_factor, max_steps, criterion, tol, scale_floor
        As for :meth:`run_to_steady_state`.

    Returns
    -------
    SteadyStateResult
        As for :meth:`run_to_steady_state`, without the ``solution``, which
        :meth:`steady_state` adds.

    Raises
    ------
    ValueError
        If ``criterion`` is not ``"norm"`` or ``"scaled_residual"``.
    """
    y0 = jnp.asarray(y0)
    tol, ss_rtol, ss_atol = (rate_on_clock(r, self.time_unit) for r in (tol, ss_rtol, ss_atol))
    if atol is None:
        atol = self._default_atol(y0, atol_factor=atol_factor)
    test = dict(criterion=criterion, ss_rtol=ss_rtol, ss_atol=ss_atol, tol=tol)
    _, floor = self._steady_forward_event(y0, scale_floor=scale_floor, **test)

    def integrate(limit, y0_, theta_, atol_, floor_):
        event, _ = self._steady_forward_event(y0_, scale_floor=floor_, **test)
        # The shared forward-solve wrapper builds the implicit solver and step
        # controller, configured as plant.solve's default integrator.
        sol = _run_diffeqsolve(
            lambda _t, y, th: rhs(y, th),
            t0=0.0,
            t1=limit,
            y0=y0_,
            args=theta_,
            saveat=diffrax.SaveAt(t1=True),
            rtol=rtol,
            atol=atol_,
            max_steps=max_steps,
            event=event,
            order=_DEFAULT_INTEGRATOR.order,
            factormax=_DEFAULT_INTEGRATOR.factormax,
        )
        return saved_steps(sol), solve_status(sol)

    def run(limit):
        solve = partial(integrate, limit)
        # Compiled once per plant and settings, where the right-hand side is one that
        # can be told apart by its influent time.
        if isinstance(rhs, _FrozenRhs):
            numbers = (float(x) for x in (limit, rtol, ss_rtol, ss_atol, tol))
            key = ("forward", rhs, criterion, int(max_steps), *numbers)
            solve = self._solve_cache.built("steady_jit", key, partial(jax.jit, solve))
        with friendly_solve_errors(what="plant steady-state fallback"):
            steps, status = solve(y0, theta, jnp.asarray(atol), jnp.asarray(floor))
            return check_solve_result(
                status, steps, max_steps=max_steps, what="plant steady-state fallback"
            )

    (ts, ys), max_time = _run_within_steps(run, max_time, self.time_unit, max_steps)
    t_final = float(ts[-1])
    state = ys[-1]
    return self._steady_forward_result(
        state,
        rhs(state, theta),
        t_final,
        max_time=max_time,
        criterion=criterion,
        tol=tol,
        floor=floor,
        ss_rtol=ss_rtol,
    )


@dataclass(frozen=True)
class _FrozenRhs:
    """``rhs(y, params)`` of ``plant`` with its influents held at ``influent_time``.

    Two of one plant are equal at the same time, so a compiled solve can be kept
    under it.
    """

    plant: Any = field(compare=False)
    influent_time: float

    def __call__(self, y, params):
        return self.plant._rhs(jnp.asarray(self.influent_time), y, params)


def _steady_rhs(self, influent_time, params, design):
    """The steady residual ``rhs(y, theta)`` and the ``theta`` it is differentiated in.

    When design variables are supplied, the differentiated quantity is the
    pytree ``theta = (params, design)`` -- the implicit-function-theorem
    gradient then flows to BOTH the kinetic parameters and the design
    overrides (e.g. the influent load). Without design, theta is just the
    parameter vector.
    """
    if design is None:
        return _FrozenRhs(self, influent_time), params

    def rhs(y, theta):
        p, d = theta
        return self._rhs(jnp.asarray(influent_time), y, p, design=d)

    return rhs, (params, design)


def _colored_steady_jacobian(self, t, params, y0, theta, tol, design):
    """The coloured PTC Jacobian builder and its forward rhs, or ``(None, None)``.

    Colored PTC needs a leak-free, cached-recycle-map forward rhs: the
    per-call recycle probing in ``_rhs(recycle_map=None)`` leaks a traced
    intermediate under the ``jit`` used for the structural pattern probe on
    a multi-model self. The cached map equals the probed map, so the
    operating point is unchanged; it is built only on the concrete,
    constant-map, design-free path (else fall back to dense). The gradient
    keeps the map-recomputing ``rhs`` (primal_rhs is forward-only), so a
    flow-setpoint parameter retains its recycle-map dependence.
    """
    if design is None and is_concrete(self, params, y0):
        with outside_trace():
            self._recycle._check_recycle_map_constant(t, y0, params)
            self._recycle._check_flow_map_constant(t, y0, params)
            cached, (rmap, _) = self._recycle.cached_rhs(t, self._split_state(y0), params)
            if rmap is not None:

                def primal_rhs(y, theta):
                    return cached(t, y, theta)

                jac_fn = self._colored.steady_jacobian_builder(primal_rhs, y0, theta, tol=tol)
                if jac_fn is not None:
                    return jac_fn, primal_rhs
    return None, None  # colored unavailable -> dense forward too


def _cached_steady_forward(self, rhs, ptc, influent_time, start):
    """Run the PTC forward solve through the plant's compiled-solve cache.

    Compiled-solve cache (the single-run compile lever). The eager
    ``while_loop`` in ``ptc_forward`` re-traces and recompiles on EVERY call
    (~12-17 s for BSM2, dominated by the plant-RHS ``jacfwd``), so a repeated
    concrete ``steady_state`` -- a temperature/SRT sweep, multistart, or
    regenerating a figure -- pays that compile each time. Persisting a jitted
    forward solver and reusing it lets JAX skip the recompile (~40 ms run
    thereafter). Used only on the **dense, design-free, concrete** path:
    the ``rhs`` recomputes the recycle map from the argument ``params``, so
    one compiled solver is correct for any params (a sweep); the colored
    primal bakes a params-derived map, the ``design`` path differentiates a
    pytree, and a traced (gradient) call needs the IFT ``custom_vjp`` and is
    amortized by the caller's own ``jit`` -- those keep ``solve_steady_state``.

    Parameters
    ----------
    self : Plant
    rhs : callable
        ``rhs(y, params)``, recomputing the recycle map from ``params``.
    ptc : dict
        The PTC options ``dt0``, ``dt_max``, ``growth_cap``, ``max_iter``,
        ``tol`` and ``nonneg``.
    influent_time : float
        The influent time ``rhs`` is evaluated at (part of the cache key).
    start : tuple
        ``(y0, params, scale_floor)``.

    Returns
    -------
    tuple
        ``ptc_forward``'s ``(state, residual, iterations, converged)``, then the rate and the
        Jacobian at the state.
    """
    from aquakin.integrate.steady import ptc_search

    key = (
        float(ptc["dt0"]),
        float(ptc["dt_max"]),
        float(ptc["growth_cap"]),
        int(ptc["max_iter"]),
        float(ptc["tol"]),
        bool(ptc["nonneg"]),
        float(influent_time),
    )

    def _fwd(y0_, params_, scale_floor_):
        found = ptc_search(rhs, params_, y0_, scale_floor=scale_floor_, **ptc)
        numbers = found.state, found.residual, found.iterations, found.converged
        return *numbers, found.rate, found.jacobian

    jitted = self._solve_cache.built("steady_jit", key, partial(jax.jit, _fwd))
    y0, params, scale_floor = start
    return jitted(y0, params, jnp.asarray(scale_floor))


def _steady_start(self, params, y0, influent_time, design):
    """The checked ``(params, y0, t)`` a steady solve starts from, its layouts built.

    ``t`` is the influent time as an array.
    """
    self._build_state_layout()
    self._build_parameter_layout()
    params = self.default_parameters() if params is None else self._coerce_params(params)
    y0 = self.initial_state() if y0 is None else jnp.asarray(y0)
    check_start_finite(self, params, y0)
    check_solve_start(self, params)
    warn_far_from_design_flow(self, float(influent_time), None)
    with outside_trace():
        t = jnp.asarray(float(influent_time))
        if design is None and is_concrete(self, params, y0):
            self._recycle._refuse_closed_loops(t, params, self._split_state(y0))
    return params, y0, t


def _search_result(state, converged, iterations, residual) -> SteadyStateResult:
    """The result of the search itself, its numbers concrete or traced."""
    return SteadyStateResult(
        state=state,
        converged=converged,
        method="ptc",
        iterations=iterations,
        residual=residual,
    )


def _check_found(self, result, sought, influent_time, rates, *, check, check_washout) -> None:
    """Check the steady state in ``result`` and set its ``check``.

    With ``check``, whether it is one (:func:`~aquakin.plant.steady_check.check_found_state`);
    with ``check_washout``, whether one that passed has lost an organism that the plant keeps
    when it is run forward (:func:`~aquakin.plant.washed_out.warn_washed_out`).

    ``sought`` holds the arguments of :func:`_forward_fallback`, ``rates`` the search's own
    rate and Jacobian at the state, or ``None``.
    """
    _, params, y0, design, *_ = sought
    if check:
        check_found_state(
            self,
            result,
            y0,
            (params, float(influent_time), design),
            _clamped_states(self, int(y0.size), True),
            found=rates,
            remedy="Compare with run_to_steady_state(), or start nearer the state you expect.",
        )
    if not check_washout:
        return
    message = warn_washed_out(self, y0, result, partial(_forward_fallback, self, *sought))
    if message is not None and result.check is not None:
        result.check = result.check.adding(CheckFinding("reached", "suspect", message))


def steady_state(
    self,
    params: jnp.ndarray | None = None,
    y0: jnp.ndarray | None = None,
    *,
    influent_time: float = 0.0,
    dt0: float = 1e-2,
    dt_max: float = 1e10,
    growth_cap: float = 10.0,
    max_iter: int = 400,
    tol: float = STEADY_TOL,
    scale_floor: float | None = None,
    nonneg: bool = True,
    design: dict | None = None,
    colored_jacobian: bool = False,
    fallback: bool = True,
    fallback_kwargs: dict | None = None,
    continuation_from: tuple | None = None,
    continuation_kwargs: dict | None = None,
    arclength: bool = True,
    arclength_kwargs: dict | None = None,
    check_washout: bool = True,
    check: bool = True,
) -> SteadyStateResult:
    """Solve the plant steady state algebraically by pseudo-transient continuation.

    Finds the root of the plant right-hand side ``F(y) = dy/dt = 0`` directly,
    rather than integrating forward until the dynamics die out
    (:meth:`run_to_steady_state`). Pseudo-transient continuation takes
    steps ``(I/dt - J) dy = F`` with the exact AD Jacobian ``J``: far from the
    root they follow the plant in time, coarsely, and near it they become full
    Newton steps, so it is robust on stiff plants (long-SRT digesters) where a
    plain Newton root-find stalls, and of several steady states it finds the one
    the plant reaches from ``y0``. Typically reaches steady state ~10x faster than
    the forward solve and to a tighter residual; see
    :mod:`aquakin.plant.steady`.

    **Differentiable.** The returned ``state`` carries the
    implicit-function-theorem gradient with respect to ``params`` (the
    iteration itself is gradient-blocked), so ``jax.grad`` of a loss on the
    steady state flows to the plant parameters -- the intended path for
    design sweeps. The diagnostic fields (``converged``, ``iterations``,
    ``residual``) and the forward fallback are only available in eager use;
    under an outer ``jit``/``grad`` trace they are traced values and the
    fallback is skipped.

    Parameters
    ----------
    params : jnp.ndarray, optional
        Plant parameters (defaults to :meth:`default_parameters`).
    y0 : jnp.ndarray, optional
        Warm start (defaults to :meth:`initial_state`). A healthy warm start
        (e.g. ``bsm2_warm_start``) converges in fewer iterations.
    influent_time : float
        Time at which to read the (constant) influent for the steady
        residual. The steady state is only well defined for a constant load;
        for a time-varying influent this samples it at ``influent_time``.
    dt0, dt_max, growth_cap : float
        The first time step to try, the largest, and the largest factor by which
        it grows from one step to the next; the steps in between follow from their
        error (see :func:`aquakin.plant.steady.ptc_forward`).
    max_iter : int
        PTC iteration cap.
    tol : float
        Convergence tolerance on the scaled residual, the largest rate at which a
        state still changes relative to its size, per the plant's time unit
        (``Plant(time_unit=...)``). The default is 1e-6 per day on every clock, which
        is 1.2e-11 per second. A number passed is on the plant's clock: ``1e-6`` on
        a clock in seconds lets a state still move by 9 % of itself per day.
    scale_floor : float or array, optional
        Floor on ``|y|`` where a rate or a step's error is taken relative to a
        state's size (so near-zero states do not distort the step length or the
        convergence criterion). Default ``None`` builds a **per-state** floor
        ``max(|y0_i|, 1e-6 * max_{j in unit(i)} |y0_j|)``: each state scaled
        by its own warm-start magnitude, and a state that starts near zero floored at
        a millionth of its unit's largest warm-start value, in that unit's own
        units. Pass a scalar or per-state array to override.
    nonneg : bool
        Clamp the state to ``>= 0`` each step (concentrations are
        non-negative). A state a unit declares signed
        in its declared layout (such as a PI controller's integral) is never
        clamped.
    design : dict, optional
        Differentiable design-variable overrides folded into the quantity the
        implicit-function-theorem gradient is taken w.r.t., so a design sweep
        can ``jax.grad`` / ``jacobian`` the steady state through them.
        Currently supports the **influent load**:
        ``design={"influent": {port: {"Q": ..., "C": ..., "T": ...}}}`` (plain
        arrays; ``T`` optional), which replaces the recorded influent at
        ``influent_time``. Example -- sensitivity of effluent ammonia to the
        influent ammonia load::

            jax.grad(lambda c: plant.steady_state(
                p, y0, design={"influent": {"feed": {"Q": Q, "C": c}}}
            ).state[eff_idx])(C_influent)
    colored_jacobian : bool
        Materialize the PTC iteration Jacobian ``dF/dy`` by column-compressed
        colored AD (one Jacobian-vector product per color rather than per
        state; BSM2 46 colors vs 167) instead of dense ``jax.jacfwd``. The
        operating point is unchanged (the colored matrix equals the dense one
        on its sparsity-pattern support: bit-identical on a single-model
        plant, identical to PTC tolerance on a multi-model plant where the
        recycle solve differs by round-off); only the per-iteration Jacobian
        cost drops. Built and guarded once concretely (falls back to dense
        with a warning on a start-state mismatch, or under a ``jit``/``grad``
        trace where the probe cannot run). **Benefit is regime-specific**
        (measured BSM2): the Jacobian build is ~2.4x cheaper and the whole
        solve ~1.9x faster *run-only under jit*, but an un-jitted one-shot
        call is compile/trace-bound, so the one-time pattern build makes it
        ~0.8x (slower). Worth enabling only when the steady solve is run
        **repeatedly under jit** (differentiable design sweeps, where compile
        amortizes) or for a much larger plant; not for a single steady state.
        Default ``False``.
    fallback : bool
        If PTC does not converge within ``max_iter`` (eager use only), fall
        back to integrating forward in time and return that result (with
        ``method="ptc->forward"``). The forward run integrates the right-hand
        side PTC was solving, with the influent frozen at ``influent_time`` (and
        any ``design`` overrides applied), not the recorded time-varying
        influent :meth:`run_to_steady_state` follows. It stops on the same test
        as PTC (``criterion="scaled_residual"`` with this call's ``tol`` and
        ``scale_floor``), and its result is ``converged`` only if its scaled
        ``residual`` is at most that ``tol``. With
        ``design`` overrides the
        ``continuation_from`` / arclength rungs are skipped: they deform the
        parameter vector alone and cannot carry the design overrides. A
        ``UserWarning`` names the skipped rung(s) when ``continuation_from`` was
        given and the direct solve did not converge.
    fallback_kwargs : dict, optional
        Extra keyword arguments for the forward fallback (those of
        :meth:`run_to_steady_state`): ``max_time`` is in the plant's own time unit,
        1000 days on every clock by default. A ``criterion``, ``tol`` or
        ``scale_floor`` given here replaces the default taken from this call;
        ``converged`` is then judged against the ``tol`` given here.
    continuation_from : tuple, optional
        A known steady state ``(params_known, y_known)``. If PTC does not
        converge (eager use only), deform from it to ``params`` by
        natural-parameter continuation (``method="continuation"``) and then,
        if ``arclength``, pseudo-arclength continuation, before the forward
        fallback. Not supported with ``design`` overrides (see ``fallback``).
    continuation_kwargs : dict, optional
        Extra keyword arguments for the continuation rung.
    arclength : bool
        Try the pseudo-arclength rung after continuation. It needs
        ``continuation_from``, and can return ``method="past_fold"`` with
        ``operating_point_exists=False`` when the branch folds before the
        target. Default ``True``.
    arclength_kwargs : dict, optional
        Extra keyword arguments for the arclength rung.
    check_washout : bool
        Check a converged state for organisms (a model's declared
        ``populations``) that a unit held in ``y0`` and has lost. The search does
        not follow the plant's path in time, so it can find a true steady state
        without them that the plant does not reach. Where one is lost, the plant is
        run forward from ``y0`` as ``fallback`` does it (with ``fallback_kwargs``;
        for at most 1000 days unless they set ``max_time``),
        and a :class:`~aquakin.plant.washed_out.WashedOutWarning` is given if the
        organism survives there or the run cannot tell. ``state`` is not changed.
        The run takes seconds to minutes and is repeated on each call; without a
        lost organism there is none. ``False`` skips the check. Skipped under a
        ``jit``/``grad`` trace, as the fallback is. Default ``True``.
    check : bool
        Check the state found, apart from the search (:mod:`aquakin.integrate.steady_check`):
        that a small disturbance of it dies out, counting everything ``y0`` held, and that it
        would not still move by more than 1 %. What was found is in the result's ``check``; a state that
        fails is not ``converged``, with a :class:`~aquakin.CheckWarning`. It takes
        milliseconds. Under a ``jit``, ``grad`` or ``vmap`` trace nothing is checked and
        ``check`` is ``None``. ``False`` skips it (``check_washout`` is a check of its own).
        Default ``True``.

    Returns
    -------
    SteadyStateResult
        ``state`` (the operating point, IFT-differentiable), ``converged``,
        ``method="ptc"``, ``iterations``, ``residual``, ``check`` and ``solution`` (``state``
        as a solution of one saved time, made when it is read). ``converged`` needs
        the residual at most ``tol`` and a Newton step from ``state`` smaller
        than the state (see :func:`aquakin.integrate.steady.ptc_forward`), so a
        state growing without bound, or one of a continuum of steady states (a
        tank with no flow through it), is not converged; its gradient raises.

    Raises
    ------
    ValueError
        If a concrete ``params`` or ``y0`` holds a NaN or an infinity, naming
        the entries.

    Warns
    -----
    InfluentRangeWarning
        When ``influent_time`` lies outside a time-varying influent record,
        where the feed is held at the nearest sample.
    CheckWarning
        When the state failed its check (see ``check``). No forward run for a lost
        organism is made then.
    WashedOutWarning
        When the state has lost an organism that ``y0`` held and the plant does
        not lose in time (see ``check_washout``).

    Examples
    --------
    >>> ss = plant.steady_state(params, y0=warm)
    >>> ss.converged, ss.iterations
    (True, 75)
    >>> g = jax.grad(lambda p: plant.steady_state(p, y0=warm).state[idx])(params)
    """
    from aquakin.integrate.steady import solve_steady_state

    self = self._solution_plant()  # the plant as it stands, compiled
    params, y0, t = _steady_start(self, params, y0, influent_time, design)
    tol = rate_on_clock(tol, self.time_unit)
    warn_if_outside_records(self.influents, float(influent_time), None, self.time_unit)

    # Per-state scaling of rates and errors (see ``_steady_scale_floor``).
    scale_floor = self._steady_scale_floor(y0, scale_floor)

    rhs, theta = _steady_rhs(self, float(influent_time), params, design)
    jac_fn, primal_rhs = None, None
    if colored_jacobian:
        jac_fn, primal_rhs = _colored_steady_jacobian(self, t, params, y0, theta, tol, design)
    # The PTC iteration's options, passed as they are to every solver below.
    ptc = dict(
        dt0=dt0,
        dt_max=dt_max,
        growth_cap=growth_cap,
        max_iter=max_iter,
        tol=tol,
        nonneg=_clamped_states(self, int(y0.size), nonneg),
    )

    def at_rest(state) -> Any:
        # What ``result.solution`` is made of, if it is read.
        return SteadyPoint(self, state, params, float(influent_time), design)

    def finish(state, converged, iterations, residual, *rates):
        # A concrete PTC result. A non-converged one escalates through the
        # fallback ladder; when no rung is configured or converges (``None``),
        # the non-converged PTC result is returned as it is. Either is checked
        # against the models' declared store limits.
        result = None
        if not converged:
            result = self._steady_fallback_ladder(
                rhs,
                params,
                y0,
                scale_floor,
                continuation_from=continuation_from,
                continuation_kwargs=continuation_kwargs,
                arclength=arclength,
                arclength_kwargs=arclength_kwargs,
                fallback=fallback,
                fallback_kwargs=fallback_kwargs,
                influent_time=influent_time,
                design=design,
                **ptc,
            )
        if result is None:
            result = _search_result(state, converged, iterations, residual)
        result.solution = at_rest(result.state)
        check_returned_state(self, result.state, params, influent_time, 3, design=design)
        sought = (rhs, params, y0, design, tol, scale_floor, fallback_kwargs)
        found = rates if result.state is state and rates else None
        which = dict(check=check, check_washout=check_washout)
        _check_found(self, result, sought, influent_time, found, **which)
        return result

    # The dense, design-free, concrete path reuses a compiled forward solver
    # (see ``_cached_steady_forward``); the others keep ``solve_steady_state``.
    under_trace = any(
        is_traced(leaf) for leaf in jax.tree_util.tree_leaves((theta, y0, scale_floor))
    )
    if design is None and jac_fn is None and not under_trace:
        y_star, residual_a, iters_a, conv_a, *rates = _cached_steady_forward(
            self, rhs, ptc, influent_time, (y0, params, scale_floor)
        )
        return finish(y_star, bool(conv_a), int(iters_a), float(residual_a), *rates)

    res = solve_steady_state(
        rhs,
        theta,
        y0,
        jac_fn=jac_fn,
        primal_rhs=primal_rhs,
        scale_floor=scale_floor,
        **ptc,
    )

    # Eager use gets concrete diagnostics and the forward fallback; under an
    # outer trace the traced values are returned as they are, skipping the
    # (un-jittable) fallback.
    diagnostics = _concrete_diagnostics(res)
    if diagnostics is None:
        result = _search_result(res.state, res.converged, res.iterations, res.residual)
        result.solution = at_rest(res.state)
        return result
    # A coloured Jacobian rests on a probed pattern, which the check does not rely on.
    rates = (res.rate, res.jacobian) if jac_fn is None else ()
    return finish(res.state, *diagnostics, *rates)
