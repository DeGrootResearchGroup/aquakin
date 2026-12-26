"""General event / discontinuity handling for the reactor and plant solves.

A plain ODE solve is continuous; many real operations are not. On/off pumps,
SBR fill/react/settle/decant phase switches, relay and saturating controllers,
dosing on/off, and tank-level limits all introduce a **discontinuity** -- either
at a *known time* (a phase schedule) or when a *state crosses a threshold* (a
level limit, a relay setpoint). Encoding these by smoothing or ``searchsorted``
gathers mislocates the switch; this module locates it exactly and applies a
**state reset / mode switch** there, then continues the solve.

Two event kinds are supported, distinguished by how the switch time is found:

* **Time events** (``Event(at_times=[...])``) fire at known times. The segment
  boundaries are static, so the solve is a fixed sequence of differentiable
  sub-solves -- ``jax.grad`` flows through the whole evented solve (the SBR /
  scheduled-dosing case). This is the AD-safe path.
* **State (root-crossing) events** (``Event(cond_fn=...)``) fire when a scalar
  ``cond_fn(t, y, args)`` crosses zero, located by a root find. The number of
  firings is data-dependent, so this path is an **eager forward driver** (it
  re-solves segment by segment) and is not differentiable through the switch;
  use a smoothed condition where a gradient through the threshold is required.

Each event optionally carries an ``apply(t, y, args) -> y`` reset that produces
the post-event state (a pump turning a flow on, an SBR decant removing volume, a
controller latching), and a ``terminal`` flag to stop the solve when it fires.
The driver (:func:`solve_with_events`) is generic over the right-hand side, so
both :meth:`BatchReactor.solve` and :meth:`Plant.solve` expose it via an
``events=`` argument.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx

from aquakin.integrate._common import (
    _assemble_settings_key,
    _run_diffeqsolve,
    friendly_solve_errors,
)
from aquakin.integrate._solver import (
    SolveAugmentation,
    build_implicit_solver,
    check_solve_result,
    outruns_dense_output,
    saved_steps,
    solve_status,
    validate_t_eval,
    with_sample_times,
)

# Relative tolerance (scaled by the span) for deciding a save time coincides with
# a segment boundary, so it is assigned to the segment ending there (its
# pre-reset value) rather than duplicated across the reset.
_BOUNDARY_ASSIGN_RTOL = 1e-9
# A state event that has fired is judged from this far past its threshold,
# relative to the largest value its condition has held (:class:`_Thresholds`):
# above the round-off of evaluating the condition, below any solver tolerance.
_SHIFT_RTOL = 1e-13
# What SegmentSettings.cache_key keys ``atol`` as: a runtime argument of the
# segment, not a compiled-in value.
_RUNTIME_ATOL = "runtime"


@dataclass
class Event:
    """A located discontinuity in a solve: a time or state trigger + a reset.

    Exactly one trigger must be given:

    * ``at_times`` -- a sequence of times (in the solve's time unit) at which the
      event fires. AD-safe: the segment boundaries are static. A time equal to
      the start of the solve fires on the initial state, before integration.
    * ``cond_fn`` -- a scalar function ``cond_fn(t, y, args)`` whose zero crossing
      (in ``direction``) is the event. Located by a root find; forward-simulation
      only (the firing count is data-dependent).

    Parameters
    ----------
    cond_fn : callable, optional
        Root-crossing condition ``cond_fn(t, y, args) -> scalar``. ``y`` is the
        full state vector (the reactor concentration vector, or the flat plant
        state); ``args`` is the solve's parameter argument. ``t`` is in the same
        time unit as ``at_times``: the solve's time unit (for
        :meth:`BatchReactor.solve` with ``time_unit=``, that unit; otherwise the
        model's native unit). The same holds for the ``t`` passed to ``apply``.
        It must be a pure function of ``(t, y, args)``: it is compiled into the
        solve between events, which is reused by every later solve with the same
        function, so a value it reads from a global or a closed-over variable
        keeps the value it had when first compiled. Pass a threshold that
        changes between solves through ``args`` (the parameters), or give the
        new solve a new function.
    at_times : sequence of float, optional
        Times at which a time event fires.
    direction : int, optional
        For a ``cond_fn`` event: ``+1`` fires only on an upward crossing
        (negative→positive), ``-1`` only downward, ``0`` (default) either way.
        Each crossing fires the event once, whether or not ``apply`` moves the
        condition. With ``0``, a state that starts exactly on the threshold does
        not fire the event by leaving it.
        An event cannot hold the state at a limit: a reset that puts the state
        back on the threshold acts once, and the state then goes on past it.
    apply : callable, optional
        State reset ``apply(t, y, args) -> y_new`` producing the post-event state
        (same shape as ``y``). ``None`` (default) leaves the state unchanged --
        useful for a pure ``terminal`` detector.
    terminal : bool, optional
        If True, the solve stops when this event fires (after applying ``apply``).
    name : str, optional
        Label for the event log (defaults to ``event{i}``).
    """

    cond_fn: Callable | None = None
    at_times: Sequence[float] | None = None
    direction: int = 0
    apply: Callable | None = None
    terminal: bool = False
    name: str | None = None

    def __post_init__(self):
        has_cond = self.cond_fn is not None
        has_times = self.at_times is not None
        if has_cond == has_times:
            raise ValueError(
                "an Event needs exactly one trigger: cond_fn (state event) OR "
                "at_times (time event)."
            )
        if self.direction not in (-1, 0, 1):
            raise ValueError("direction must be -1, 0 or +1.")
        if self.at_times is not None:
            ts = [float(t) for t in self.at_times]
            if any(b <= a for a, b in itertools.pairwise(ts)):
                raise ValueError("at_times must be strictly increasing.")
            self.at_times = ts

    @property
    def is_time_event(self) -> bool:
        return self.at_times is not None


class SegmentEnds(NamedTuple):
    """The state where each segment of an evented solve ended.

    ``t`` holds the end times, ``(n,)``, in the solve's native unit; ``before``
    and ``after`` the state there, ``(n, n_state)``, before and after the resets
    of the events that fired.
    """

    t: jnp.ndarray
    before: jnp.ndarray
    after: jnp.ndarray


@dataclass
class EventedResult:
    """Output of :func:`solve_with_events`.

    Attributes
    ----------
    ts : jnp.ndarray
        Output times, shape ``(n_t,)`` -- the requested ``t_eval`` grid, or, when
        ``t_eval`` is None, the time the solve ended (``t1``, or the firing time
        of a terminal event that stopped it early).
    ys : jnp.ndarray
        States at ``ts``, shape ``(n_t, n_state)``. A reported time that
        coincides with an event firing carries the **pre-reset** (left-limit)
        state, whether it comes from ``t_eval`` or is the final time reported
        when ``t_eval`` is None.
    log : list[tuple[float, str]]
        The fired events, in order, as ``(time, name)`` -- the audit trail of
        switch times.
    ends : SegmentEnds, optional
        The state at each firing the solve stopped at, whether or not ``t_eval``
        holds it, and at its end. ``None`` when it ended before a segment.
    """

    ts: jnp.ndarray
    ys: jnp.ndarray
    log: list = field(default_factory=list)
    ends: SegmentEnds | None = None


@dataclass(frozen=True, eq=False)
class SegmentSettings:
    """The integrator settings every segment of an evented solve shares.

    Bundles the integrator settings of the one-segment solve
    :func:`build_segment_solver` compiles, so the builder's signature stays
    short. All but ``atol`` are baked into the program; ``atol`` is passed to it
    at every call. It holds an array (``atol``), so it is not itself hashable;
    :meth:`cache_key` gives the hashable key over the baked-in values.

    Attributes
    ----------
    rtol : float
        Relative step tolerance.
    atol : float or jnp.ndarray
        Absolute step tolerance, scalar or shape ``(n_state,)``.
    max_steps : int
        Step budget of each segment.
    dtmax : float or None
        Step cap (native time), ``None`` for uncapped.
    adjoint : diffrax.AbstractAdjoint or None
        The diffrax adjoint, ``None`` for the default.
    order : int
        ESDIRK order of the canonical solver (3 or 5).
    factormax : float or None
        Cap on the PID step growth, ``None`` for the diffrax default.
    solver : diffrax.AbstractSolver or None
        An explicit solver override, ``None`` for the canonical one.
    root_rtol, root_atol : float
        Tolerances of the root find that locates a state event.
    max_segments : int
        Safety cap on the number of state-event segments (a runaway-event
        guard). Read by the eager driver, not compiled.
    """

    rtol: float
    atol: object
    max_steps: int = 100_000
    dtmax: float | None = None
    adjoint: diffrax.AbstractAdjoint | None = None
    order: int = 5
    factormax: float | None = None
    solver: diffrax.AbstractSolver | None = None
    root_rtol: float = 1e-6
    root_atol: float = 1e-9
    max_segments: int = 10_000

    def cache_key(self):
        """Hashable key over every setting the compiled segment bakes in.

        The solver settings in the field order every compiled-solve cache
        shares (:func:`~aquakin.integrate._cache._assemble_settings_key`),
        followed by the root-find tolerances. ``atol`` is not among them: it is
        a runtime argument of the segment (:func:`build_segment_solver`), so a
        solve at another floor (a start at another scale, which
        ``state_scaled_atol`` lowers it for) reuses the program. Its shape is
        JAX's to key.
        """
        key = _assemble_settings_key(
            self.rtol,
            _RUNTIME_ATOL,
            self.adjoint,
            self.dtmax,
            self.max_steps,
            self.order,
            self.factormax,
            self.solver,
        )
        return (key, float(self.root_rtol), float(self.root_atol))


def root_events_of(events: Sequence[Event]) -> list[Event]:
    """The state (root-crossing) events of ``events``, in order."""
    return [ev for ev in events if not ev.is_time_event]


def segment_signature(events: Sequence[Event]) -> tuple:
    """Hashable description of the state events a compiled segment locates.

    The compiled one-segment solve built by :func:`build_segment_solver`
    depends on the events only through the state events' ``cond_fn`` and
    ``direction`` (in order: their position indexes the fired mask). Time
    events, ``apply`` resets, ``terminal`` flags and names are handled by the
    eager driver between segments and do not enter the compiled program. Each
    ``cond_fn`` is keyed by its own equality, which for a plain function is its
    identity, so reusing the same :class:`Event` objects reuses the compile.

    Parameters
    ----------
    events : sequence of Event
        The events of the solve.

    Returns
    -------
    tuple
        ``((cond_fn, direction), ...)`` over the state events; ``()`` when
        there are only time events.
    """
    return tuple((ev.cond_fn, ev.direction) for ev in root_events_of(events))


def build_segment_solver(
    make_rhs: Callable,
    settings: SegmentSettings,
    root_events: Sequence[Event],
    *,
    has_t_eval: bool,
):
    """Build the jit-compiled one-segment solve of the event driver.

    Each segment is integrated by the canonical :func:`_run_diffeqsolve` -- the
    **same** integrator (``build_implicit_solver`` + ``PIDController`` +
    adjoint) the plain reactor / plant solves use -- adding only the
    per-segment ``saveat`` and the terminating ``diffrax.Event`` of the state
    events. The segment bounds, the save times, the initial state, the
    parameters and the right-hand-side context are all **runtime arguments**,
    so one compiled program serves every segment of a solve and every repeat
    solve: a caller that keeps the returned function (keyed by the settings,
    ``has_t_eval`` and :func:`segment_signature`) pays the compile once.

    Parameters
    ----------
    make_rhs : callable
        ``make_rhs(ctx) -> rhs`` building ``rhs(t, y, args)`` from the runtime
        context ``ctx`` (a pytree; e.g. the plant's cached recycle maps). It is
        called inside the trace, so it must be traceable.
    settings : SegmentSettings
        The integrator settings shared by every segment.
    root_events : sequence of Event
        The state events, located by a terminating ``diffrax.Event``.
    has_t_eval : bool
        Whether the solve reports a ``t_eval`` grid (the segment then keeps its
        dense output and evaluates it on the grid).

    Returns
    -------
    callable
        ``solve_segment(ctx, y0, span, args, t_eval, tol, atol, shifts)``, with
        ``span`` the segment's ``(t0, t1)``, returning
        ``((t_end, y_end, fired, mask, ys), status)``, the solve's
        :class:`~aquakin.integrate._solver.SolveStatus` for
        :func:`~aquakin.integrate._solver.check_solve_result`
        beside the outputs: where the segment stopped and its
        state there, whether a state event stopped it, the per-state-event
        fired flags, and -- with ``has_t_eval`` -- the state at every ``t_eval``
        point (meaningful for the points in ``(t0, t_end]``; a point within
        ``tol`` of ``t_end`` reports the exact end state), else ``None``.
        ``shifts`` holds each state event's threshold (:class:`_Thresholds`).
    """

    def terminating_event(shifts):
        if not root_events:
            return None
        return diffrax.Event(
            [
                _Condition(_condition(ev), shift)
                for ev, shift in zip(root_events, shifts, strict=True)
            ],
            root_finder=optx.Newton(rtol=settings.root_rtol, atol=settings.root_atol),
            direction=[
                None if ev.direction == 0 else bool(ev.direction == 1) for ev in root_events
            ],
        )

    # The grid is read from the dense output, which is cubic Hermite: a solver of
    # higher order steps onto the grid instead, so a reported value is a step end.
    land_on_grid = has_t_eval and outruns_dense_output(
        build_implicit_solver(
            settings.rtol, settings.atol, order=settings.order, solver=settings.solver
        )
    )
    # ``atol`` reaches the program at every call; the closure keeps none, so a
    # cached segment built under an outer trace holds no tracer.
    settings = dataclasses.replace(settings, atol=None)

    @jax.jit
    def solve_segment(ctx, y0, span, args, t_eval, tol, atol, shifts):
        t0, t1 = span
        rhs = make_rhs(ctx)
        if land_on_grid:
            rhs = _landing_on(rhs, t_eval)
        sol = _run_diffeqsolve(
            rhs,
            t0=t0,
            t1=t1,
            y0=y0,
            args=args,
            saveat=diffrax.SaveAt(t1=True, dense=has_t_eval),
            rtol=settings.rtol,
            atol=atol,
            adjoint=settings.adjoint,
            max_steps=settings.max_steps,
            dtmax=settings.dtmax,
            event=terminating_event(shifts),
            order=settings.order,
            factormax=settings.factormax,
            solver=settings.solver,
        )
        ts_saved, ys_saved = saved_steps(sol)
        t_end = ts_saved[-1]
        y_end = ys_saved[-1]
        fired = sol.result == diffrax.RESULTS.event_occurred
        if not root_events:
            mask = ()
        else:
            assert sol.event_mask is not None, "a solve with an Event reports its mask"
            mask = tuple(sol.event_mask)
        ys = None
        if has_t_eval:
            # A point at the segment end takes the exact end state rather than
            # the dense interpolant (evaluating diffrax dense output exactly at
            # the right boundary is an edge case that can return NaN, and the
            # end state is the documented pre-reset boundary value). Points
            # outside the segment are evaluated at its midpoint, a safe interior
            # time; the driver discards them.
            at_end = t_eval >= t_end - tol
            inside = (t_eval > t0) & ~at_end
            t_safe = jnp.where(inside, t_eval, 0.5 * (t0 + t_end))
            ys = jax.vmap(sol.evaluate)(t_safe)
            ys = jnp.where(at_end[:, None], y_end, ys)
        return (t_end, y_end, fired, mask, ys), solve_status(sol)

    return solve_segment


def _landing_on(rhs, t_eval):
    """``rhs`` with ``t_eval`` among its step times; for a right-hand side
    carrying running integrals (a :class:`~aquakin.integrate._solver.SolveAugmentation`),
    its state's own right-hand side, which is what the solve steps."""
    if isinstance(rhs, SolveAugmentation):
        return eqx.tree_at(lambda r: r.rhs, rhs, with_sample_times(rhs.rhs, t_eval))
    return with_sample_times(rhs, t_eval)


@dataclass(frozen=True)
class TimeSchedule:
    """Where the time events of a solve split it, and which fire at each split.

    The one rule for both event solves with static times: the driver of this
    module and the segmented discrete adjoint
    (:mod:`~aquakin.integrate.segmented_adjoint`).

    Attributes
    ----------
    edges : tuple of float
        The start, each distinct event time inside the span, and the end.
    firing : tuple of tuple of Event
        The events that fire at the start of each segment, in the order given
        (those at the solve's own start first), ``len(edges) - 1`` entries. An
        event at the very end changes no reported state and is not among them.
    tol : float
        How close two times are one.
    """

    edges: tuple[float, ...]
    firing: tuple[tuple[Event, ...], ...]
    tol: float

    @staticmethod
    def due(events: Sequence[Event], t: float, tol: float, after: float = -np.inf) -> list[Event]:
        """The time events with a time within ``tol`` of ``t`` that is past ``after``."""
        return [
            ev
            for ev in events
            if ev.at_times and any(abs(t - s) <= tol and s > after for s in ev.at_times)
        ]

    @classmethod
    def of(cls, events: Sequence[Event], t0: float, t1: float) -> TimeSchedule:
        """The schedule of ``events`` over ``(t0, t1)``; state events are not in it."""
        tol = _BOUNDARY_ASSIGN_RTOL * max(1.0, abs(t1 - t0))
        inside = sorted({t for ev in events for t in (ev.at_times or []) if t0 + tol < t < t1})
        edges = [t0]
        for t in inside:
            if t > edges[-1] + tol:
                edges.append(t)
        firing = [cls.due(events, t0, tol)]
        firing += [cls.due(events, b, tol, after=a + tol) for a, b in itertools.pairwise(edges)]
        return cls((*edges, t1), tuple(map(tuple, firing)), tol)


def apply_resets(events_to_fire, t, y, args):
    """Apply the ``apply`` resets of the fired events in order; return new ``y``
    and whether any was terminal."""
    terminal = False
    for ev in events_to_fire:
        if ev.apply is not None:
            y = jnp.asarray(ev.apply(t, y, args))
        terminal = terminal or ev.terminal
    return y, terminal


def solve_with_events(
    rhs: Callable,
    y0: jnp.ndarray,
    args,
    *,
    t0: float,
    t1: float,
    t_eval: jnp.ndarray | None,
    events: Sequence[Event],
    rtol: float,
    atol,
    max_steps: int = 100_000,
    dtmax: float | None = None,
    adjoint: diffrax.AbstractAdjoint | None = None,
    order: int = 5,
    factormax: float | None = None,
    solver=None,
    root_rtol: float = 1e-6,
    root_atol: float = 1e-9,
    max_segments: int = 10_000,
) -> EventedResult:
    """Integrate ``rhs`` from ``t0`` to ``t1`` with located events + state resets.

    The solve is split into segments at the event times; between segments the
    fired events' ``apply`` resets produce the new state. With **only time
    events** the segment boundaries are static and every sub-solve is
    differentiable, so ``jax.grad`` flows through the whole call, and the call
    can be wrapped in ``jax.jit`` (``t_eval`` may then be traced). With any
    **state event** the driver runs eagerly (the firing times are discovered at
    runtime) and is forward-simulation only.

    Every segment runs one compiled solve, built once per call; the plant and
    batch-reactor ``events=`` paths keep it across calls as well.

    Parameters
    ----------
    rhs : callable
        ``rhs(t, y, args) -> dy/dt``.
    y0 : jnp.ndarray
        Initial state, shape ``(n_state,)``.
    args
        Parameter argument threaded to ``rhs``, the event ``cond_fn`` / ``apply``.
    t0, t1 : float
        Integration interval.
    t_eval : jnp.ndarray, optional
        Output times (strictly ascending, within ``[t0, t1]``). ``None`` returns only
        the final state.
    events : sequence of Event
        The events to locate.
    rtol, atol, max_steps, dtmax, adjoint, order, factormax, solver
        Integrator settings (as for the plain solve), threaded into every
        segment so the event path's integration matches a plain solve exactly.
    root_rtol, root_atol : float
        Tolerances of the root find that locates a state event.
    max_segments : int
        Safety cap on the number of state-event segments (a runaway-event guard).

    Returns
    -------
    EventedResult

    Raises
    ------
    ValueError
        If a concrete ``t_eval`` is not 1-D, lies outside ``[t0, t1]`` or is
        not strictly ascending (a repeated time included).
    """
    settings = SegmentSettings(
        rtol=rtol,
        atol=atol,
        max_steps=max_steps,
        dtmax=dtmax,
        adjoint=adjoint,
        order=order,
        factormax=factormax,
        solver=solver,
        root_rtol=root_rtol,
        root_atol=root_atol,
        max_segments=max_segments,
    )
    solve_segment = build_segment_solver(
        lambda ctx: rhs, settings, root_events_of(events), has_t_eval=t_eval is not None
    )
    return run_segmented(
        solve_segment,
        None,
        y0,
        args,
        t_span=(t0, t1),
        t_eval=t_eval,
        events=events,
        settings=settings,
    )


def run_segmented(
    solve_segment,
    ctx,
    y0,
    args,
    *,
    t_span,
    t_eval,
    events,
    settings,
) -> EventedResult:
    """Run the segmented event solve with a (possibly cached) segment solver.

    The shared back half of :func:`solve_with_events` and the plant /
    batch-reactor ``events=`` paths: it labels unnamed events, checks
    ``t_eval``, and drives the segments, translating a segment that exhausts
    its step budget into the friendly remedy message.

    Parameters
    ----------
    solve_segment : callable
        The one-segment solve from :func:`build_segment_solver`, built for the
        state events of ``events`` and for ``t_eval is not None``.
    ctx
        Runtime right-hand-side context passed to ``solve_segment``.
    y0 : jnp.ndarray
        Initial state, shape ``(n_state,)``.
    args
        Parameter argument threaded to the RHS and the events.
    t_span : (float, float)
        Integration interval ``(t0, t1)``.
    t_eval : jnp.ndarray or None
        Strictly ascending output times within ``t_span``, or ``None`` for the
        final state only. May be traced (its values are then not checked).
    events : sequence of Event
        The events to locate.
    settings : SegmentSettings
        The settings ``solve_segment`` was built with; the driver reads its
        ``max_steps`` (named in the remedy message) and ``max_segments``.

    Returns
    -------
    EventedResult
    """
    events = list(events)
    if not events:
        raise ValueError("solve_with_events needs at least one Event.")
    # Label unnamed events on copies so the caller's Event objects are untouched.
    events = [
        ev if ev.name is not None else dataclasses.replace(ev, name=f"event{i}")
        for i, ev in enumerate(events)
    ]
    t0, t1 = float(t_span[0]), float(t_span[1])
    if t_eval is not None:
        t_eval = jnp.asarray(t_eval, dtype=float)
        # The shared check; it skips the values of a traced grid (an outer jit).
        validate_t_eval(t_eval, t0, t1)

    # Wrap the segmented drive so a segment exhausting the integrator step budget
    # re-raises the friendly remedy message instead of the raw equinox
    # MaxStepsReached chatter.
    with friendly_solve_errors(what="event solve"):
        return _drive(solve_segment, ctx, y0, args, t0, t1, t_eval, events, settings)


def _drive(solve_segment, ctx, y0, args, t0, t1, t_eval, events, settings):
    """Segmented event driver, shared by the time- and state-event cases.

    With **no** state event the segment boundaries are the static time-event
    schedule, no terminating ``diffrax.Event`` is used, and nothing branches on
    traced state -- so the whole drive is a fixed sequence of differentiable
    sub-solves: ``jax.grad`` flows through it and it traces under ``jax.jit``.
    With a state event the firing time is located by a root find and discovered
    at runtime, so the loop is eager (forward simulation).

    Output convention: a ``t_eval`` point that coincides with an event time is
    emitted with its **pre-reset** (left-limit) value -- it belongs to the
    segment ending at the event -- so both paths agree on the boundary value and
    the reset defines the next segment's initial condition. A small time
    tolerance makes that assignment robust to the root finder's float error. The
    final state reported when ``t_eval`` is None follows the same convention (an
    event at exactly ``t1``, or a terminal event, is applied and logged, but the
    reported state is its pre-reset value), so ``t_eval=None`` and
    ``t_eval=[t_end]`` agree. A time event at exactly ``t0`` is applied to the
    initial state before the first segment (a ``t_eval`` point at ``t0`` still
    reports the pre-reset initial state).

    The ``t_eval`` points are assigned to segments by mask (each point to the
    first segment whose end it does not exceed, by more than the tolerance), so
    the grid need not be concrete. Each segment's solve result is checked with
    ``settings.max_steps``; ``settings.max_segments`` caps a state-event loop.

    A right-hand side carrying running integrals (a
    :class:`~aquakin.integrate.quadrature.Quadrature`) returns them after the
    state. Each segment integrates them from zero; the driver adds those of the
    solve it keeps (not a state-event retry's) across the segments, applies
    every reset and event condition to the state alone, and reports the rows as
    ``[state; integrals]``, each integral from ``t0``.
    """
    root_events = root_events_of(events)
    has_root = bool(root_events)
    schedule = TimeSchedule.of(events, t0, t1)
    tol = schedule.tol
    # A runtime argument of every segment, as a float array so a scalar and an
    # array floor each trace once.
    atol = jnp.asarray(settings.atol, dtype=float)
    time_times = schedule.edges[1:-1]

    log = []
    y = jnp.asarray(y0)
    n = y.shape[0]
    carried = _Carried()
    out = claimed = None
    if t_eval is not None:
        # Points at the very start (t == t0) take the initial state.
        claimed = t_eval <= t0 + tol
        out = jnp.where(claimed[:, None], y, jnp.zeros((t_eval.shape[0], y.shape[0]), y.dtype))
    seg_t0 = t0
    # The reported final time/state when t_eval is None: the end of the last
    # segment, before any reset applied there (the pre-reset convention).
    t_report, y_report = t0, y

    # Time events at exactly t0 act on the initial state before integration.
    firing = list(schedule.firing[0])
    y, terminal = apply_resets(firing, t0, y, args)
    for ev in firing:
        log.append((t0, ev.name))
    if terminal:
        return _assemble(out, claimed, t_eval, y, t_report, y_report, log, carried)
    thresholds = _Thresholds(root_events, args, t0, y)

    n_iter = settings.max_segments if has_root else len(time_times) + 1
    for _ in range(n_iter):
        if seg_t0 >= t1:
            break
        next_time = next((t for t in time_times if t > seg_t0 + tol), t1)
        seg_t1 = min(next_time, t1)
        if seg_t1 <= seg_t0:
            seg_t0 = seg_t1
            continue
        stop = _Segment(
            solve_segment, ctx, args, t_eval, tol, atol, settings.max_steps, n, thresholds.shifts
        )
        if has_root:
            t_end, y_end, stopped, ys, integrals = stop.earliest_root(
                root_events, y, seg_t0, seg_t1
            )
        else:
            _, y_end, _, _, ys, integrals = stop.solve(y, seg_t0, seg_t1)
            t_end, stopped = seg_t1, []
        if thresholds.guessed_wrong(stopped, t_end - seg_t0 <= tol):
            continue  # solved again from the same start, judged from the other side
        carried.add(integrals)
        t_report, y_report = t_end, y_end

        # Emit the t_eval points in (previous end, t_end] (pre-reset); out and
        # claimed are set exactly when t_eval is given.
        if t_eval is not None and out is not None and claimed is not None:
            own = ~claimed & (t_eval <= t_end + tol)
            out = jnp.where(own[:, None], ys, out)
            carried.claim(own)
            claimed = claimed | own

        # Determine which events fire at the segment end and apply their resets:
        # the state events that stopped it, then every time event due there. A
        # state event that fires within the tolerance of a time event's time
        # ends the segment there too, and the next segment starts past that
        # time, so the time event fires now or never. A time at the segment's
        # start was applied when the previous segment ended.
        firing = list(stopped)
        firing += TimeSchedule.due(events, t_end, tol, after=seg_t0 + tol)
        y, terminal = apply_resets(firing, t_end, y_end, args)
        carried.end(t_end, y_end, y)
        for ev in firing:
            log.append((t_end, ev.name))
        thresholds.after(stopped, t_end, y_end, y)
        seg_t0 = t_end
        if terminal:
            break
    else:
        if has_root:
            raise RuntimeError(
                f"event solve exceeded max_segments={settings.max_segments}; a state "
                f"event may be firing repeatedly without advancing (check its "
                f"apply reset moves the state off the threshold)."
            )

    return _assemble(out, claimed, t_eval, y, t_report, y_report, log, carried)


class _Carried:
    """What the driver carries across segments: the state at each segment's end,
    and the running integrals, if the right-hand side has any.

    ``total`` is each integral from the solve's start to the end of the last
    accepted segment; ``rows`` its values at the ``t_eval`` points claimed so
    far (zero at the points before the first segment). Both stay ``None`` for a
    plain right-hand side.
    """

    def __init__(self):
        self.total = None
        self.rows = None
        self._segment_rows = None
        self._ends = []

    def end(self, t, before, after) -> None:
        """Record the state at an accepted segment's end, before and after the
        resets there."""
        self._ends.append((t, before, after))

    @property
    def ends(self) -> SegmentEnds | None:
        """The recorded segment ends, ``None`` without one."""
        if not self._ends:
            return None
        return SegmentEnds(
            *(jnp.stack([jnp.asarray(x) for x in c]) for c in zip(*self._ends, strict=True))
        )

    def add(self, integrals) -> None:
        """Add an accepted segment's integrals, ``(at its end, at its t_eval
        points or None)`` from :meth:`_Segment.solve`, to the total; ``None``
        for a plain right-hand side."""
        if integrals is None:
            return
        at_end, at_points = integrals
        start = jnp.zeros_like(at_end) if self.total is None else self.total
        self.total = start + at_end
        if at_points is not None:
            self._segment_rows = start + at_points
            if self.rows is None:
                self.rows = jnp.zeros_like(self._segment_rows)

    def claim(self, own):
        """Take the integrals at the ``t_eval`` points ``own`` from the last segment."""
        if self._segment_rows is not None and self.rows is not None:
            self.rows = jnp.where(own[:, None], self._segment_rows, self.rows)

    def joined(self, state):
        """``state`` with the integrals at its end appended (a single state)."""
        return state if self.total is None else jnp.concatenate([state, self.total])


@dataclass(frozen=True)
class _Segment:
    """One segment's solve: the compiled ``solve_segment`` with what every
    call of a drive passes it, checked as :func:`_drive` checks a segment."""

    solve_segment: Callable
    ctx: object
    args: object
    t_eval: object
    tol: float
    atol: object
    max_steps: int
    n: int
    shifts: np.ndarray

    def solve(self, y, t0, t1) -> tuple[Any, ...]:
        """``(t_end, y_end, fired, mask, ys, integrals)`` of the segment from
        ``(t0, y)`` to ``t1``.

        ``y_end`` and ``ys`` hold the state's ``n`` entries alone. A right-hand
        side carrying running integrals returns them after the state; they come
        back as ``integrals``, ``(at the end, at the t_eval points or None)``,
        each from ``t0``, and ``None`` for a plain right-hand side. The driver
        adds them only for the solve it keeps.
        """
        segment, result = self.solve_segment(
            self.ctx, y, (t0, t1), self.args, self.t_eval, self.tol, self.atol, self.shifts
        )
        t_end, y_end, fired, mask, ys = check_solve_result(
            result, segment, max_steps=self.max_steps, what="event solve"
        )
        if y_end.shape[0] == self.n:
            return t_end, y_end, fired, mask, ys, None
        integrals = (y_end[self.n :], None if ys is None else ys[:, self.n :])
        ys = None if ys is None else ys[:, : self.n]
        return t_end, y_end[: self.n], fired, mask, ys, integrals

    def earliest_root(self, root_events, y, t0, t1):
        """The segment from ``(t0, y)``, ended at the earliest root of any state event.

        Diffrax root-finds only the first-listed event whose condition crossed
        in a step, so when two cross in one step the segment can end at the
        later root, past the other's threshold, which would then never fire.
        So after each stop, an event that also crossed since ``t0`` (diffrax's
        own test, :func:`_crossed`) has its root earlier: the segment is solved
        again to just short of the stop, where that root stops it first. Roots
        within ``tol`` of each other fire together.

        Returns
        -------
        t_end : float
        y_end : jnp.ndarray
            The state at ``t_end``, before any reset.
        stopped : list of Event
            The state events firing at ``t_end`` (none when none stopped it).
        ys : jnp.ndarray or None
            The segment's ``t_eval`` states, as :func:`build_segment_solver` gives them.
        integrals : tuple or None
            The running integrals of the solve kept (:meth:`solve`).
        """
        t_end, y_end, fired, mask, ys, integrals = self.solve(y, t0, t1)
        while bool(fired):
            stopped = [ev for ev, m in zip(root_events, mask, strict=True) if bool(m)]
            crossed = [
                ev
                for ev, shift in zip(root_events, self.shifts, strict=True)
                if ev not in stopped and _crossed(ev, shift, (t0, y), (t_end, y_end), self.args)
            ]
            earlier = float(t_end) - self.tol
            if not crossed or earlier <= t0:
                return float(t_end), y_end, stopped + crossed, ys, integrals
            retry = self.solve(y, t0, earlier)
            if not bool(retry[2]):
                # Each crossed root is within tol of this stop: they fire together.
                return float(t_end), y_end, stopped + crossed, ys, integrals
            t_end, y_end, fired, mask, ys, integrals = retry
        return float(t_end), y_end, [], ys, integrals


class _Thresholds:
    """Where each state event's crossing is judged: its condition less a shift.

    A segment starts at the root the last one stopped at, and that root lies a
    round-off before the threshold as often as past it. A reset that leaves the
    condition where it was (a dose of another species) would then have the
    next segment's first step cross the same threshold again, firing the event a
    second time, or without end. So an event that fired and whose condition its
    reset did not move is judged from just past its threshold: its shift puts
    the condition there at the segment's start, by an amount of the size of the
    round-off (:data:`_SHIFT_RTOL` of the largest value the condition has held),
    and the event fires again only on a new crossing.

    An event of ``direction=0`` is past its threshold on the other side from the
    one it started the segment on. One that starts exactly on its threshold is on
    neither: leaving it is not a crossing, but which way it leaves is not known
    until it moves. It is judged from one side as a guess, and a stop at the
    segment's very start says the guess was the wrong side (:meth:`guessed_wrong`).

    A boolean condition has no threshold, and is not shifted: one that still
    holds after its reset fires again at the solver's next step.

    Attributes
    ----------
    shifts : np.ndarray
        One per state event, in the solve's order; 0 until an event fires or
        starts on its threshold.
    """

    def __init__(self, root_events, args, t, y):
        self.root_events = root_events
        self.args = args
        self.shifts = np.zeros(len(root_events))
        value = self._values(t, y)
        self._largest = np.abs(value)
        self._guessed: set[int] = set()
        for i, ev in enumerate(root_events):
            if ev.direction == 0 and value[i] == 0.0 and not _is_boolean(ev, t, y, args):
                self._guess(i, value[i], self.shifts)
        self._start = value

    def _values(self, t, y) -> np.ndarray:
        return np.asarray([float(_condition(ev)(t, y, self.args)) for ev in self.root_events])

    def _margin(self, i) -> float:
        """A round-off in event ``i``'s own scale."""
        return float(_SHIFT_RTOL * self._largest[i] + np.finfo(float).tiny)

    def _guess(self, i, value, shifts) -> None:
        shifts[i] = value - self._margin(i)
        self._guessed.add(i)

    def guessed_wrong(self, stopped, at_start: bool) -> bool:
        """Whether a stop is only an event leaving the threshold it started on,
        by the other side than the one guessed. The guess is then turned round,
        for the segment to be solved again; nothing fires.

        Parameters
        ----------
        stopped : list of Event
            The state events the segment stopped at.
        at_start : bool
            Whether it stopped at its own start, to the tolerance on times.
        """
        wrong = [i for i in self._guessed if at_start and self.root_events[i] in stopped]
        self._guessed.clear()
        if wrong:
            shifts = self.shifts.copy()
            for i in wrong:
                shifts[i] = 2.0 * self._start[i] - shifts[i]
            self.shifts = shifts
        return bool(wrong)

    def after(self, stopped, t, before, y) -> None:
        """Set the shifts for a segment starting at ``(t, y)``, where the state
        was ``before`` ahead of the resets and the events ``stopped`` fired."""
        if not self.root_events:
            return
        old, new = self._values(t, before), self._values(t, y)
        self._largest = np.fmax(self._largest, np.fmax(np.abs(old), np.abs(new)))
        shifts = self.shifts.copy()  # the last segment may still hold the array
        for i, ev in enumerate(self.root_events):
            if _is_boolean(ev, t, y, self.args):
                continue
            margin = self._margin(i)
            if ev in stopped:
                # Past the threshold: in the event's direction, or for either
                # one, away from the side the segment started on.
                far = ev.direction or -np.sign(self._start[i] - self.shifts[i])
                held = abs(new[i]) <= abs(old[i]) + margin
                shifts[i] = new[i] - far * (abs(new[i]) + margin) if held else 0.0
            elif abs(new[i] - old[i]) > margin:
                shifts[i] = 0.0  # another event's reset moved the condition
                if ev.direction == 0 and new[i] == 0.0:
                    self._guess(i, new[i], shifts)
        self.shifts, self._start = shifts, new


def _condition(ev: Event) -> Callable:
    assert ev.cond_fn is not None, "a state event has a cond_fn (Event.__post_init__)"
    return ev.cond_fn


def _is_boolean(ev: Event, t, y, args) -> bool:
    return jnp.issubdtype(jnp.asarray(_condition(ev)(t, y, args)).dtype, jnp.bool_)


def _crossed(ev: Event, shift, before, after, args) -> bool:
    """Whether the state event ``ev``'s condition, less its ``shift``, crossed
    between the ``(t, y)`` points ``before`` and ``after``, in its direction: the
    test diffrax applies across a step (a boolean condition crosses when it holds)."""
    fn = _Condition(_condition(ev), shift)
    new = jnp.asarray(fn(after[0], after[1], args))
    if jnp.issubdtype(new.dtype, jnp.bool_):
        return bool(new)
    old = jnp.sign(fn(before[0], before[1], args))
    new = jnp.sign(new)
    if ev.direction == 0:
        return bool(old != new)
    if ev.direction == 1:
        return bool((old <= 0) & (new > 0))
    return bool((old > 0) & (new <= 0))


@dataclass(frozen=True)
class _InRequestedTime:
    """An event callable that receives ``t`` in the solve's requested unit.

    ``fn(t / factor, y, args)`` for a native-time ``t``. A value object rather
    than a lambda so two conversions of the same ``fn`` compare equal, which
    lets a compiled segment keyed on a state event's ``cond_fn``
    (:func:`segment_signature`) be reused across solves.
    """

    fn: Callable
    factor: float

    def __call__(self, t, y, args):
        return self.fn(t / self.factor, y, args)


def events_to_native_time(events: Sequence[Event], time_factor: float) -> list[Event]:
    """Convert events from a solve's requested time unit to the native unit.

    Returns copies (the caller's :class:`Event` objects are not modified) whose
    ``at_times`` are scaled into native time, and whose ``cond_fn`` / ``apply``
    are wrapped so they still receive ``t`` in the requested unit.

    Parameters
    ----------
    events : sequence of Event
        Events expressed in the requested time unit.
    time_factor : float
        Native time units per requested time unit (``t_native = t * factor``),
        as returned by :func:`aquakin.integrate._common.to_native_time`.

    Returns
    -------
    list of Event
        The converted copies (the input list itself when ``time_factor == 1``).
    """
    if time_factor == 1.0:
        return list(events)

    def rescale(fn):
        return None if fn is None else _InRequestedTime(fn, float(time_factor))

    return [
        dataclasses.replace(
            ev,
            at_times=None if ev.at_times is None else [t * time_factor for t in ev.at_times],
            cond_fn=rescale(ev.cond_fn),
            apply=rescale(ev.apply),
        )
        for ev in events
    ]


class _Condition(eqx.Module):
    """``cond_fn(t, y, args)`` less ``shift`` (:class:`_Thresholds`), as the
    ``(t, y, args, **kwargs)`` diffrax calls. ``shift`` is a leaf, so it stays a
    runtime argument of the compiled segment. A boolean condition takes none."""

    cond_fn: Callable = eqx.field(static=True)
    shift: jax.typing.ArrayLike

    def __call__(self, t, y, args, **kwargs):
        value = jnp.asarray(self.cond_fn(t, y, args))
        if jnp.issubdtype(value.dtype, jnp.bool_):
            return value
        return value - self.shift


def _assemble(out, claimed, t_eval, y_final, t_end, y_end, log, carried):
    """Build the final EventedResult on the requested ``t_eval`` grid.

    ``out`` holds the states emitted on ``t_eval`` so far, ``claimed`` which of
    its rows are filled. A terminal event that stopped the solve early leaves
    the unreached ``t_eval`` points unfilled: they take the final post-event
    state ``y_final`` (the solve holds there after terminating), so ``ys``
    always matches the ``t_eval`` shape. With ``t_eval`` None the result is the
    single point ``(t_end, y_end)``: the time the solve actually stopped and its
    pre-reset state there. Running integrals the driver ``carried`` follow
    the state in each row (an unreached point takes their final values).
    """
    if t_eval is None:
        ys = carried.joined(y_end)[None, :]
        return EventedResult(ts=jnp.asarray([t_end]), ys=ys, log=log, ends=carried.ends)
    ys = jnp.where(claimed[:, None], out, y_final)
    if carried.rows is not None and carried.total is not None:
        ys = jnp.concatenate([ys, jnp.where(claimed[:, None], carried.rows, carried.total)], axis=1)
    return EventedResult(ts=t_eval, ys=ys, log=log, ends=carried.ends)
