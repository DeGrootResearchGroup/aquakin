"""The dynamic solve of a :class:`~aquakin.plant.plant.Plant`.

:func:`solve` integrates the assembled plant over a time span and routes the
request to one of four paths: the cached forward solve (``jax_adjoint``), the
lean ``forward_fast`` loop, the cap-free discrete adjoint (``stable_adjoint``)
and the segmented located-event solve. The three jit builders that compile
those paths, the argument validation and the one-time diagnostics they share
live here too.

Every function takes the plant as its first argument and is bound onto
:class:`Plant` as a method (see ``plant.py``), so ``plant.solve(...)`` is
unchanged. The first argument keeps the name ``self`` because these are the
plant's methods: ``inspect.signature(Plant.solve)`` is part of the public
contract, and it lists that argument.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import diffrax
import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.tracing import is_traced
from aquakin.integrate._cache import solver_cache_key
from aquakin.integrate._common import (
    DifferentiationConfig,
    IntegratorConfig,
    concrete_settings_key,
    friendly_solve_errors,
    to_native_time,
)
from aquakin.integrate._config import (
    DTMAX_PLANT_INTEGRATOR,
    FORWARD_STABLE_DIFF,
    FORWARD_THROUGH_SOLVE_DIFF,
    STABLE_REVERSE_DIFF,
    THROUGH_SOLVE_DIFF,
    refuse_stable_dtmax,
    stable_adjoint_step_budget,
)
from aquakin.integrate._solver import (
    SampledCallable,
    check_solve_result,
    check_tolerances,
    configured_solver,
    jitted_span_solve,
    require_increasing_t_span,
    validate_t_eval,
    warn_if_dtmax_not_rescaled,
)
from aquakin.integrate.batch_run import Dose, as_events
from aquakin.integrate.colored_jacobian import wants_colored_jacobian
from aquakin.integrate.discrete_adjoint import esdirk_adjoint_solve, esdirk_adjoint_trajectory
from aquakin.integrate.events import (
    Event,
    SegmentSettings,
    TimeSchedule,
    build_segment_solver,
    events_to_native_time,
    root_events_of,
    run_segmented,
    segment_signature,
)
from aquakin.integrate.quadrature import Quadrature, split_quadrature
from aquakin.integrate.seam import _check_finite_entries, _coerce_atol, _run_diffeqsolve
from aquakin.integrate.segmented_adjoint import (
    refuse_undifferentiable_events,
    segmented_adjoint_solve,
)
from aquakin.plant.biogas import per_day_factor
from aquakin.plant.boundary_flux import BoundaryFlux, FluxLayout, flux_integrand, flux_layout
from aquakin.plant.collapse import collapse_diagnoser
from aquakin.plant.flow_setpoint import influent_constant_values, influent_with_parameters
from aquakin.plant.influent import (
    InfluentExpression,
    InfluentSeries,
    _varies_in_time,
    warn_if_outside_records,
)
from aquakin.plant.mineral_check import check_plant_minerals
from aquakin.plant.results import (
    PlantSolution,
)
from aquakin.plant.solved_plant import solved_copy
from aquakin.plant.units import (
    CycleEventSource,
    InletFlowCheckedUnit,
    SampledInputUnit,
    SwitchingSetpointUnit,
    VolumeScheduledUnit,
)


def inlet_flow_errors(self, t0: float, t1: float, params) -> list[ValueError]:
    """What each :class:`~aquakin.plant.units.InletFlowCheckedUnit` refuses about
    its inlets over ``(t0, t1)`` (plant clock): one ``ValueError`` per unit.

    Each input port is given the influent feeding it (already on the plant's
    clock, its named constants at ``params``) or ``None`` when another unit
    feeds it. The one check both :meth:`Plant.solve` (which raises the first)
    and :meth:`Plant.check` (which reports them all) run, so the two agree.
    """
    errors = []
    for name, unit in self.units.items():
        if isinstance(unit, InletFlowCheckedUnit):
            try:
                unit.check_inlet_flows(_unit_inlets(self, name, unit, params), t0, t1)
            except ValueError as exc:
                errors.append(exc)
    return errors


def _check_inlet_flows(self, t0: float, t1: float, params) -> None:
    """Raise the first :func:`inlet_flow_errors` finding, before a solve."""
    errors = inlet_flow_errors(self, t0, t1, params)
    if errors:
        raise errors[0]


def _unit_inlets(self, name: str, unit, params) -> dict:
    """``{port: influent or None}`` for each input port of unit ``name``: the
    influent feeding it (on the plant's clock, its named constants at
    ``params``), or ``None`` when another unit feeds it (its flow is not known
    before the solve)."""
    inlets = {}
    for port in unit.input_ports:
        source = next(
            (c for c in self.connections if c.to_unit == name and c.to_port == port), None
        )
        # Only an edge from an influent (no source unit) carries an influent record.
        if source is not None and source.from_unit is None:
            inlets[port] = influent_with_parameters(self, source.from_port, params)
        else:
            inlets[port] = None
    return inlets


def volume_schedule_errors(self, t0: float, t1: float, params, y0) -> list[ValueError]:
    """What each :class:`~aquakin.plant.units.VolumeScheduledUnit` refuses about
    its schedule over ``(t0, t1)``, from its state in ``y0`` and the influents
    feeding it: one ``ValueError`` per unit whose volume leaves the tank.

    The one check both :meth:`Plant.solve` (which raises the first) and
    :meth:`Plant.check` (which reports them all) run, so the two agree. Empty
    when ``params`` or ``y0`` is traced, whose values are not known.
    """
    if any(is_traced(v) for v in (params, y0)):
        return []
    states = self._split_state(y0)
    errors = []
    for name, unit in self.units.items():
        if isinstance(unit, VolumeScheduledUnit):
            try:
                unit.check_volume_schedule(
                    states[name],
                    self._params_for_unit(name, params),
                    _unit_inlets(self, name, unit, params),
                    t0,
                    t1,
                )
            except ValueError as exc:
                errors.append(exc)
    return errors


def _check_span(self, t_span, units) -> tuple[float, float]:
    """The span :meth:`Plant.check` reads ``units``' schedules over: ``t_span``,
    or one cycle of the longest ``cycle_period`` from ``t = 0`` when ``None``."""
    if t_span is None:
        t_span = (0.0, max(float(u.cycle_period) for u in units))
    return require_increasing_t_span(t_span)


def check_volume_budget(self, t_span) -> list[str]:
    """The volume-budget findings of :meth:`Plant.check`, as messages.

    Runs :func:`volume_schedule_errors` from the plant's default parameters and
    initial state over ``t_span``, or over one cycle of the longest schedule
    from ``t = 0`` when ``t_span`` is ``None``. Empty for a plant with no
    :class:`~aquakin.plant.units.VolumeScheduledUnit`.
    """
    scheduled = [u for u in self.units.values() if isinstance(u, VolumeScheduledUnit)]
    if not scheduled:
        return []
    t0, t1 = _check_span(self, t_span, scheduled)
    self._build_state_layout()
    self._build_parameter_layout()
    errors = volume_schedule_errors(self, t0, t1, self.default_parameters(), self.initial_state())
    return [str(exc) for exc in errors]


def check_inlet_schedules(self, t_span) -> list[str]:
    """The inlet-flow findings of :meth:`Plant.check`, as messages.

    Runs :func:`inlet_flow_errors` from the plant's default parameters over
    ``t_span``, or over one cycle of the
    longest inlet schedule from ``t = 0`` when ``t_span`` is ``None``. Empty
    for a plant with no :class:`~aquakin.plant.units.InletFlowCheckedUnit`.
    """
    checked = [u for u in self.units.values() if isinstance(u, InletFlowCheckedUnit)]
    if not checked:
        return []
    t0, t1 = _check_span(self, t_span, checked)
    self._build_state_layout()  # puts the influents on the plant's clock, as a solve does
    self._build_parameter_layout()
    errors = inlet_flow_errors(self, t0, t1, self.default_parameters())
    return [str(exc) for exc in errors]


def _check_volume_schedules(self, t0: float, t1: float, params, y0) -> None:
    """Raise the first :func:`volume_schedule_errors` finding, before a solve."""
    errors = volume_schedule_errors(self, t0, t1, params, y0)
    if errors:
        raise errors[0]


def _concrete_teval_key(t_eval):
    """Hashable cache key for a concrete ``t_eval`` (or ``None``).

    Returns ``(key, is_concrete)``. A traced ``t_eval`` (the solve running under
    an outer trace) cannot be materialised into a key, so ``is_concrete`` is
    ``False`` and the caller bypasses the compiled-solve cache.
    """
    if t_eval is None:
        return None, True
    try:
        return tuple(float(x) for x in jnp.asarray(t_eval)), True
    except (jax.errors.ConcretizationTypeError, TypeError):
        return None, False


def _auto_colored(n_states, min_states):
    """The ``colored_jacobian="auto"`` choice for a plant solve.

    The one size gate behind :meth:`Plant.colored_jacobian_decision`, the forward
    solve and the stable-adjoint backward, so the reported choice is the one the
    solves make.

    Parameters
    ----------
    n_states : int
        The plant's flat state length.
    min_states : int
        The gate, :attr:`Plant._COLORED_MIN_STATES` (read off the
        instance, so a per-plant override applies).

    Returns
    -------
    str
        ``"colored"`` when ``n_states >= min_states``, else ``"dense"``.
    """
    return "colored" if wants_colored_jacobian("auto", n_states, min_states) else "dense"


def _solve_initial_state(self, y0):
    """The solve's initial state: the per-unit defaults, or a caller-supplied
    warm start (e.g. a previously-computed steady state -- the standard way to
    start a dynamic-influent run, avoiding the stiff clean-start transient),
    checked against the plant's state size."""
    if y0 is None:
        return self.initial_state()
    y0 = jnp.asarray(y0)
    if y0.shape != (self._total_state_size,):
        raise ValueError(f"y0 has shape {y0.shape}, expected ({self._total_state_size},)")
    return y0


class _FlatNames:
    """The names of a flat plant vector's entries, built on the first lookup.

    :func:`check_start_finite` names only the entries it refuses, so a solve
    whose start is finite never builds the names.
    """

    def __init__(self, build):
        self._build = build
        self._names: dict[int, str] | None = None

    def __getitem__(self, index) -> str:
        names = self._names = self._build() if self._names is None else self._names
        return names.get(int(index), f"[{int(index)}]")


def check_start_finite(self, params, y0, *, state_label: str = "y0") -> None:
    """Refuse a concrete ``params`` or ``y0`` holding a NaN or an infinity.

    The check the reactors run on their ``C0`` and ``params``, shared by the
    plant's solve entry points (:meth:`Plant.solve`, :meth:`Plant.steady_state`)
    and :meth:`Plant.steady_state_sensitivity` at a given ``state``: a
    non-finite start would otherwise exhaust the step budget and be reported
    as a stiff transient, or give NaN sensitivities silently. Each refused
    entry is named, ``"<unit>.<state>"`` in ``y0`` and ``"<model>.<param>"`` or
    ``"<unit>.<setting>"`` in ``params``. A traced value is not checked.

    Parameters
    ----------
    params : jax.typing.ArrayLike
        The flat plant parameter vector.
    y0 : jax.typing.ArrayLike
        The flat plant state.
    state_label : str
        The argument name the message gives the state by (``"state"`` for a
        caller that takes it under that name).

    Raises
    ------
    ValueError
        If either vector holds a non-finite entry.
    """
    _check_finite_entries(
        state_label,
        y0,
        _FlatNames(
            lambda: {
                i: f"{unit}.{name}"
                for unit, entries in self._named_positions().items()
                for name, i in entries.items()
            }
        ),
    )
    _check_finite_entries(
        "params", params, _FlatNames(lambda: {i: n for n, i in self._plant_param_index().items()})
    )


def _solve_start(self, params, y0, atol, rtol):
    """The parameters, initial state and absolute tolerance a solve starts from.

    Builds the layouts, pads ``params`` (default :meth:`default_parameters`),
    checks ``y0`` (default the per-unit initial states), refuses a non-finite
    start (:func:`check_start_finite`) or tolerances no solve can meet
    (:func:`~aquakin.integrate._solver.check_tolerances`, as the reactors do)
    and resolves ``atol``:
    ``None`` is a per-component noise floor, ``rtol`` times the operating
    magnitudes (the warm start and the per-unit defaults), so a g/m³ plant
    solves without a fixed tiny floor forcing the step ceiling, and tightening
    ``rtol`` tightens the floor with it.

    Returns
    -------
    params, y0, atol : jnp.ndarray
    """
    self._build_state_layout()
    self._build_parameter_layout()
    params = self.default_parameters() if params is None else self._coerce_params(params)
    y0 = _solve_initial_state(self, y0)
    check_start_finite(self, params, y0)
    check_tolerances(rtol, atol)
    if atol is None:
        return params, y0, self._default_atol(y0, atol_factor=rtol)
    return params, y0, _coerce_atol(atol, self._total_state_size)


def _native_window(self, t_span: tuple[float, float], t_eval, time_unit, dtmax):
    """The solve window in the plant's native (rate-constant) time unit.

    ``t_span`` / ``t_eval`` are converted from a caller-supplied
    ``time_unit``; the returned factor scales back on output.

    Returns
    -------
    t0, t1 : float
    t_eval : jnp.ndarray or None
    time_factor : float
    """
    t_span, t_eval, time_factor = to_native_time(self.time_unit, time_unit, t_span, t_eval)
    warn_if_dtmax_not_rescaled(dtmax, self.time_unit, time_unit, time_factor)
    t0, t1 = float(t_span[0]), float(t_span[1])
    if not (t1 > t0):
        raise ValueError(f"t_span end must exceed start; got ({t0}, {t1}).")
    if t_eval is not None:
        t_eval = jnp.asarray(t_eval)
    return t0, t1, t_eval, time_factor


def _window_events(self, events, t0, t1, time_factor, params):
    """Check the solve window and collect its events, in the native time unit.

    Auto-collects located phase-transition events that units declare (an
    SBRUnit's cycle boundaries), merged with any user-supplied events, so the
    integrator lands exactly on every phase switch without the caller
    hand-listing them. ``cycle_events`` takes the native-time span. The user's
    events are in the requested time unit, so copies of them are converted to
    native first (the unit events are already native). Between the two, the
    inlet flows are checked and a window outside the influent records warns.

    Returns
    -------
    list of Event or None
        The events to locate, or ``None`` when there are none.
    """
    if events is not None:
        if any(isinstance(ev, Dose) for ev in events):
            events = as_events(events, _state_index(self))
        events = events_to_native_time(events, time_factor)
    _check_inlet_flows(self, t0, t1, params)
    warn_if_outside_records(self.influents, t0, t1, self.time_unit)
    unit_events: list[Event] = []
    for unit in self.units.values():
        if isinstance(unit, CycleEventSource):
            unit_events.extend(unit.cycle_events(t0, t1))
    if unit_events:
        events = (list(events) + unit_events) if events is not None else unit_events
    return events


def _state_index(self) -> dict[str, int]:
    """The flat plant state's entries by ``"<unit>.<state name>"``, which a
    :class:`~aquakin.Dose` names."""
    self._build_state_layout()
    return {
        f"{unit}.{name}": i
        for unit, entries in self._named_positions().items()
        for name, i in entries.items()
    }


def _stable_events(events, params, y0, *, gradient: str, balance: bool) -> bool:
    """Whether an evented solve takes the segmented stable discrete adjoint: a
    differentiated one, under the default ``diff``, whose events all have known
    times. ``balance=True`` and a terminal event are kept on the solve that
    differentiates through each segment."""
    if gradient != "auto" or not any(is_traced(v) for v in (params, y0)):
        return False
    if not all(ev.is_time_event for ev in events):
        refuse_undifferentiable_events(events, "A differentiated (or jitted) Plant.solve")
    return not balance and not any(ev.terminal for ev in events)


def input_sample_times(self) -> jnp.ndarray | None:
    """The sample times of the plant's time-varying records.

    Those are the influent records and the records units read
    (:class:`~aquakin.plant.units.SampledInputUnit`: a played-back signal, a
    sensor's noise). Each is interpolated linearly between its samples, and the
    step controller sees it only at a step's stages: once the plant is quiet
    one step can span a short feature of a record (a pulse, a storm peak) with
    no stage inside it, see an error estimate of zero and be accepted. Every
    dynamic solve therefore ends a step on each of these times
    (:func:`sampled_rhs`). An influent record whose samples are all equal, or
    one that is traced (its times cannot be read), adds none.

    Returns
    -------
    jnp.ndarray or None
        The distinct sample times, ascending, on the plant's clock; ``None``
        when no record varies.
    """
    times = [
        np.asarray(series.t)
        for series in self.influents.values()
        if isinstance(series, InfluentSeries)
        and not is_traced(series.t)
        and _varies_in_time(series)
    ]
    for unit in self.units.values():
        if isinstance(unit, SampledInputUnit):
            unit_times = unit.input_sample_times()
            if unit_times is not None:
                times.append(np.asarray(unit_times))
    return jnp.asarray(np.unique(np.concatenate(times))) if times else None


def switch_times(self, params) -> list[jnp.ndarray]:
    """Where the plant's expressions of time switch, read at ``params``.

    The ``step`` calls of each patterned influent
    (:meth:`~aquakin.plant.influent.InfluentExpression.switch_times`) and of
    each unit's setpoints written as expressions
    (:class:`~aquakin.plant.units.SwitchingSetpointUnit`), their named
    constants read from ``params`` as the right-hand side reads them, so a
    switch a parameter moves is found where the solve puts it, traced or not.
    Only a ``step`` whose argument is affine in ``t`` is located; one such as
    ``step(sin(t))`` is not (``docs/influents.md``).

    Parameters
    ----------
    params : jnp.ndarray
        The plant's parameter vector, possibly traced.

    Returns
    -------
    list of jnp.ndarray
        One array of times per source that has any, on the plant's clock.
    """
    times = [
        series.switch_times(influent_constant_values(self, name, params))
        for name, series in self.influents.items()
        if isinstance(series, InfluentExpression)
    ]
    times += [
        unit.setpoint_switch_times(self._params_for_unit(name, params))
        for name, unit in self.units.items()
        if isinstance(unit, SwitchingSetpointUnit)
    ]
    return [t for t in times if t.shape[0]]


def sampled_rhs(self, rhs: Callable, params) -> Callable:
    """The plant right-hand side ``rhs`` marked with the times it must step onto.

    Every route of a dynamic solve integrates this, so each step ends on every
    sample of a time-varying record (:func:`input_sample_times`) and on every
    switch of an expression of time (:func:`switch_times`, read at
    ``params``). The switch times are a fixed input of the controller, never
    differentiated, so their gradient is stopped.

    Parameters
    ----------
    rhs : callable
        A plant right-hand side ``rhs(t, y, params, ...)``.
    params : jnp.ndarray
        The parameters the solve runs at, possibly traced.

    Returns
    -------
    callable
        A :class:`~aquakin.integrate._solver.SampledCallable` around ``rhs``,
        or ``rhs`` itself when there is nothing to step onto.
    """
    records = input_sample_times(self)
    parts = [] if records is None else [records]
    parts += [jax.lax.stop_gradient(t) for t in switch_times(self, params)]
    if not parts:
        return rhs
    return SampledCallable(rhs, jnp.sort(jnp.concatenate(parts)))


def _auto_gradient(params, y0, *, event, adjoint, dtmax):
    """The route ``gradient="auto"`` takes.

    A concrete forward solve takes the fast cached jax_adjoint path; a solve
    under reverse-mode differentiation (params/y0 are tracers) takes the
    cap-free stable_adjoint, so a stiff plant gradient is finite by default.
    ``event=`` / ``adjoint=`` / ``dtmax=`` are jax_adjoint-only, so their
    presence pins jax_adjoint.
    """
    differentiating = any(is_traced(v) for v in (params, y0) if v is not None)
    pin_jax = event is not None or adjoint is not None or dtmax is not None
    return "jax_adjoint" if (pin_jax or not differentiating) else "stable_adjoint"


def solve(
    self,
    t_span: tuple[float, float],
    t_eval: jnp.ndarray | None = None,
    params: jnp.ndarray | None = None,
    *,
    rtol: float = 1e-6,
    atol: float | jnp.ndarray | None = None,
    y0: jnp.ndarray | None = None,
    integrator: IntegratorConfig = IntegratorConfig(),
    diff: DifferentiationConfig = DifferentiationConfig(),
    time_unit: str | None = None,
    event: diffrax.Event | None = None,
    events: Sequence[Event] | None = None,
    progress_meter: diffrax.AbstractProgressMeter | None = None,
    forward_fast: bool = False,
    balance: bool = False,
) -> PlantSolution:
    """Integrate the plant over ``t_span``.

    Parameters
    ----------
    t_span : (float, float)
        ``(t_start, t_end)`` in the plant's time unit (``plant.time_unit``,
        typically days for BSM-family) unless ``time_unit`` is given.
    t_eval : jnp.ndarray, optional
        Save times, strictly ascending and within ``t_span``. If ``None``
        only the endpoint is saved.
    params : jnp.ndarray, optional
        Flat plant parameter vector. Defaults to :meth:`default_parameters`.
    rtol, atol : float or array, optional
        Solver tolerances. ``atol=None`` sets a per-component noise floor of
        ``rtol`` times each state's operating magnitude, so ``rtol`` alone sets
        the accuracy; tighten it, not ``atol``, for a more accurate solve or
        gradient. An ``integrator`` that gives ``rtol`` or ``atol`` replaces the
        value here.
    y0 : jnp.ndarray, optional
        Warm-start initial state (e.g. a previously-computed steady state),
        shape ``(total_state_size,)``. Defaults to the per-unit initial states.
    integrator : IntegratorConfig, optional
        Integrator / step configuration. ``order`` selects Kvaerno3 (default,
        fast) or Kvaerno5; ``factormax`` caps the PID step-growth (default 3);
        ``dtmax`` caps the step (set it only for a reverse gradient *through*
        the solve, ``diff.method='through_solve'``); ``max_steps`` is the step
        budget; ``solver`` is an explicit override (honoured verbatim);
        ``rtol`` / ``atol``, when given, replace the arguments of those names;
        ``colored_jacobian`` ({"auto", True, False}) selects sparse colored-AD
        materialization of the per-step Jacobian. ``"auto"`` (default) colours
        a plant of at least 50 states (BSM1 and BSM2 yes, a plant of a few
        tanks no): its forward solve, which gives the dense trajectory to
        round-off, and the ``mode='reverse', method='stable'`` backward's
        ``df/dy`` build; ``True`` forces colouring on both paths; ``False``
        disables it. Reported by :meth:`colored_jacobian_decision`.
    diff : DifferentiationConfig, optional
        How a gradient / sensitivity flows through the solve.
        ``mode='reverse', method='stable'`` (the default) routes a plain
        concrete forward solve to the fast cached path and a reverse-mode
        differentiated solve to the cap-free hand-written discrete adjoint
        (:func:`~aquakin.esdirk_adjoint_solve`) -- finite for a stiff plant
        with no ``dtmax`` to tune. ``mode='reverse', method='through_solve'``
        differentiates *through* the diffrax solve (``RecursiveCheckpointAdjoint``;
        needs a ``dtmax`` cap for a stiff plant). ``mode='forward',
        method='through_solve'`` builds a forward-capable adjoint so
        ``jax.jvp`` / ``jacfwd`` flow through the solve. ``mode='forward',
        method='stable'`` is the augmented variational solve -- not supported
        here; call :meth:`solve_sensitivity` / :meth:`dynamic_sensitivity`.
        ``check_finite`` raises on a non-finite gradient; ``adjoint_max_steps``
        bounds the discrete-adjoint backward-scan buffer (it must exceed the
        forward step count); ``adjoint_low_memory`` replays each forward step
        in the backward pass instead of saving the ``~n_stages``x dense buffer
        (memory for compute; the gradient can differ from the default's by
        about the solver tolerance). Passing ``event=`` pins the forward
        ``jax_adjoint`` path.
    time_unit : str, optional
        The unit ``t_span`` / ``t_eval`` are in (``"s"``/``"min"``/``"h"``/
        ``"d"``). Default ``None`` uses the plant's native time unit. When
        given, the input times are converted to the native unit for the solve
        and ``solution.t`` is reported back in ``time_unit``. ``dtmax`` stays in
        the native unit, and a ``UserWarning`` says so when both are set.
    event : diffrax.Event, optional
        The low-level single terminating event (used internally by
        :meth:`run_to_steady_state`); pins the forward ``jax_adjoint`` path.
    events : sequence of Event, optional
        Located plant-wide discontinuities (on/off pumps, SBR phase switches,
        dosing on/off, tank-level limits). The monolithic solve is split into
        segments at the firings and ``solution.events_log`` records them.
        Event times (``at_times``, the ``t`` passed to ``cond_fn`` /
        ``apply``, and the log times) use the same unit as ``t_span``.
        Time-only events keep ``jax.grad`` finite and the solve traceable
        under ``jax.jit``; a state event makes the run a forward simulation.
        The compiled solve between events is kept per plant and reused. Mutually exclusive with ``event=`` and with
        ``diff=DifferentiationConfig(method='stable')`` reverse differentiation.
    progress_meter : diffrax.AbstractProgressMeter, optional
        A diffrax progress meter for a long forward solve.
    forward_fast : bool, optional
        Use the lean non-AD forward integrator (no diffrax adjoint machinery):
        a much faster compile + run for a one-off forward solve, but the result
        is NOT differentiable and it needs concrete ``params``/``y0``. It runs
        its own hand-rolled ESDIRK and honours only ``rtol`` / ``atol`` /
        ``integrator.max_steps``; a non-default integrator ``solver`` /
        ``order`` / ``factormax`` / ``dtmax`` / ``colored_jacobian`` is
        **rejected** (rather than silently dropped).
    balance : bool, optional
        Also integrate everything that crosses the plant's boundary (each
        influent, dose, unit output, reaction, aeration transfer and vented
        gas) on the solver's own steps, into ``solution.boundary_flux``, so
        :meth:`mass_balance` of the solution does not depend on ``t_eval``.
        The states solved are the same, bit for bit; the solve costs one more
        evaluation of the boundary terms per stage. Default ``False``. Not with
        ``forward_fast`` or a solve differentiated through the stable discrete
        adjoint.

    Returns
    -------
    PlantSolution

    Raises
    ------
    ValueError
        If a concrete ``params`` or ``y0`` holds a NaN or an infinity (naming
        the entries), if ``rtol`` is not finite, ``>= 0`` and below 1, or
        ``atol`` not finite and ``>= 0``, or if both are zero; or if a
        concrete ``t_eval`` is not 1-D, lies outside ``t_span`` or is not
        strictly ascending; or if ``balance=True`` meets ``forward_fast`` or
        the stable discrete adjoint.
    """
    # Resolve the public config objects into the internal primitive locals the
    # rest of this method (and the build helpers) operate on. IntegratorConfig
    # carries the step machinery; DifferentiationConfig carries the AD mode.
    rtol, atol = integrator.tolerances(rtol, atol)
    solver = configured_solver(integrator)
    factormax = integrator.factormax
    colored_jacobian = integrator.colored_jacobian
    dtmax = integrator.dtmax
    max_steps = int(integrator.max_steps)
    order = int(integrator.order)
    # DifferentiationConfig -> the internal gradient / adjoint routing, a pure
    # decode of (mode, method); the combination checks are _validate_solve_args.
    gradient, adjoint, adjoint_max_steps, adjoint_low_memory = self._resolve_diff_config(diff)
    params, y0, atol_eff = _solve_start(self, params, y0, atol, rtol)
    t0, t1, t_eval, _time_factor = _native_window(self, t_span, t_eval, time_unit, dtmax)
    if t_eval is not None:
        validate_t_eval(t_eval, t0, t1)  # both routes below, events= included
    # Events the caller gave, not a unit's own phase switches alone: a traced solve of
    # those keeps the driver's steps, so it equals the eager one.
    asked_events = events is not None
    events = _window_events(self, events, t0, t1, _time_factor, params)
    _check_volume_schedules(self, t0, t1, params, y0)
    # Reject incompatible argument combinations BEFORE any concrete solve work
    # (the affinity/recycle-map probes below call _resolve_flows, which would
    # raise an obscure error on an intentionally-minimal plant).
    self._validate_solve_args(
        events=events,
        event=event,
        integrator=integrator,
        forward_fast=forward_fast,
        gradient=gradient,
        params=params,
        y0=y0,
        balance=balance,
    )

    # Run before the events branch too, so an events-only plant (an SBR/control
    # study) still gets these diagnostics and the cached recycle map.
    self._run_one_time_guards(t0, params, y0)

    # What every route below takes: the window, the start, the tolerances and
    # the time unit to report in.
    window = (t0, t1, t_eval, params, y0)
    common = dict(rtol=rtol, atol=atol_eff, time_factor=_time_factor, time_unit=time_unit)
    # The routes that can integrate the boundary fluxes take what to report as one.
    flux = flux_layout(self, t0, y0, params) if balance else None
    tolerances = dict(rtol=rtol, atol=atol_eff)
    report = _Report(_time_factor, time_unit, flux)
    # What both routes of the stable discrete adjoint take, with and without events.
    stable = dict(
        solver=solver,
        factormax=factormax,
        order=order,
        colored_jacobian=colored_jacobian,
        adjoint_max_steps=stable_adjoint_step_budget(max_steps, adjoint_max_steps),
        adjoint_low_memory=adjoint_low_memory,
    )
    if asked_events and _stable_events(events, params, y0, gradient=gradient, balance=balance):
        return _solve_stable_segments(self, window, events, report, **stable, **tolerances)
    if events is not None:
        # (argument combinations validated above, before the concrete checks)
        return self._solve_with_events(
            *window,
            events,
            dtmax=dtmax,
            adjoint=adjoint,
            max_steps=max_steps,
            order=order,
            factormax=factormax,
            solver=solver,
            report=report,
            **tolerances,
        )

    if gradient == "auto":
        gradient = _auto_gradient(params, y0, event=event, adjoint=adjoint, dtmax=dtmax)
    if gradient == "stable_adjoint":
        _refuse_stable_balance(balance)
        return self._solve_stable_adjoint(
            *window, adjoint=adjoint, dtmax=dtmax, event=event, **stable, **common
        )

    if forward_fast:
        sol = self._solve_forward_fast(*window, max_steps=max_steps, **common)
        if sol is not None:
            return sol

    return self._solve_jax_adjoint(
        *window,
        event=event,
        adjoint=adjoint,
        dtmax=dtmax,
        max_steps=max_steps,
        progress_meter=progress_meter,
        solver=solver,
        factormax=factormax,
        order=order,
        colored_jacobian=colored_jacobian,
        report=report,
        **tolerances,
    )


@dataclass(frozen=True)
class _Report:
    """What a solve reports besides its states: the unit its times are given in
    (``time_factor`` from native, ``time_unit``) and, for ``balance=True``, the
    layout of the boundary fluxes it integrated (``None`` otherwise)."""

    time_factor: float
    time_unit: str | None
    flux: FluxLayout | None = None


def _refuse_stable_balance(balance: bool) -> None:
    """Refuse ``balance=True`` on a solve routed to the stable discrete adjoint,
    whose hand-written backward carries no boundary fluxes."""
    if balance:
        raise ValueError(
            "balance=True integrates the boundary fluxes in the forward diffrax solve; "
            f"a solve differentiated through the stable discrete adjoint ({STABLE_REVERSE_DIFF}) "
            f"does not carry them. Differentiate through the solve ({THROUGH_SOLVE_DIFF}), "
            "or solve without balance=True."
        )


def _resolve_diff_config(diff):
    """Decode a public :class:`DifferentiationConfig` into internal routing.

    Pure translation of ``(diff.mode, diff.method)`` into the internal
    ``(gradient, adjoint, adjoint_max_steps, adjoint_low_memory)`` primitives
    the solve dispatch operates on:

    * ``reverse`` + ``stable``        -> ``gradient="auto"`` (a concrete forward
      solve routes to the cached fast path; a differentiated one to the
      cap-free discrete adjoint)
    * ``reverse`` + ``through_solve`` -> ``gradient="jax_adjoint"`` (differentiate
      through the diffrax solve)
    * ``forward`` + ``through_solve`` -> ``gradient="jax_adjoint"`` with a
      forward-mode ``adjoint`` (``jvp`` / ``jacfwd`` flow through the solve)

    Raises ``ValueError`` for a malformed config (bad ``mode`` / ``method``) or
    the ``forward`` + ``stable`` augmented variational solve, which
    :meth:`solve` does not serve (call :meth:`solve_sensitivity` /
    :meth:`dynamic_sensitivity`). Cross-argument combination checks live in
    :meth:`_validate_solve_args`.
    """
    diff.validated()
    if diff.mode == "forward" and diff.method == "stable":
        raise ValueError(
            f"{FORWARD_STABLE_DIFF} is "
            "the augmented variational solve; call plant.solve_sensitivity "
            "(or plant.dynamic_sensitivity) for it, not plant.solve."
        )
    # ``method="stable"`` routes through the plant's own ``"auto"`` dispatch
    # (concrete forward solve -> cached fast path; a differentiated one ->
    # cap-free discrete adjoint) rather than the canonical "stable_adjoint";
    # otherwise differentiate through the diffrax solve. The forward-mode
    # adjoint object (for forward + through_solve) is the config's.
    gradient = "auto" if diff.method == "stable" else "jax_adjoint"
    adjoint = diff.reactor_adjoint()
    return gradient, adjoint, int(diff.adjoint_max_steps), bool(diff.adjoint_low_memory)


def _validate_solve_args(
    self, *, events, event, integrator, forward_fast, gradient, params, y0, balance=False
):
    """Reject incompatible :meth:`solve` argument combinations up front.

    Raises ``ValueError`` for: an out-of-range ``gradient`` /
    ``integrator.colored_jacobian``; the reverse-``stable`` gradient (routed as
    ``gradient='auto'``) paired with an ``integrator.dtmax`` cap, which it
    cannot honour (it forms its own cap-free discrete adjoint -- ``dtmax`` is
    meaningful only when differentiating *through* the diffrax solve,
    ``method='through_solve'``); ``events=`` with the low-level ``event=`` or
    with ``colored_jacobian=True`` (the segmented located-event solve builds no
    coloured Jacobian; it takes ``integrator.solver`` and
    ``persistent_newton`` through ``configured_solver``, as the plain solve
    does); and ``forward_fast`` with
    ``events=`` / the internal ``"stable_adjoint"`` route / traced inputs (it is a
    non-differentiable concrete-only path) / a non-default integrator
    ``solver`` / ``order`` / ``factormax`` / ``dtmax`` / ``colored_jacobian`` /
    ``persistent_newton``
    (it honours only ``rtol`` / ``atol`` / ``max_steps``).
    """
    # Single-argument validity + the stable-vs-dtmax cross-check, folded here
    # from solve() so every combination check lives in one place.
    if gradient not in ("auto", "jax_adjoint", "stable_adjoint"):
        raise ValueError(
            f"gradient must be 'auto', 'jax_adjoint' or 'stable_adjoint'; got {gradient!r}."
        )
    if integrator.colored_jacobian not in (True, False, "auto"):
        raise ValueError(
            f"colored_jacobian must be True, False or 'auto'; got {integrator.colored_jacobian!r}."
        )
    # gradient == "auto" is exactly reverse+stable (see _resolve_diff_config):
    # it forms its own cap-free discrete adjoint and controls its own steps, so
    # an explicit dtmax cap alongside it is a usage error. Catching it here
    # keeps the later "auto" routing from silently treating dtmax as a request
    # to pin the jax_adjoint path.
    if gradient == "auto":
        refuse_stable_dtmax(integrator.dtmax, DTMAX_PLANT_INTEGRATOR)

    if events is not None:
        if event is not None:
            raise ValueError(
                "pass either events= (the user-facing located-event API) or "
                "the low-level event= (a single diffrax terminating event), "
                "not both."
            )
        # The located-event solve runs a segmented solve through the diffrax
        # path (with the resolved adjoint), so the cap-free reverse *stable*
        # discrete adjoint -- which has no segmented form -- cannot back it.
        # ``method="stable"`` is the default and routes a concrete events solve
        # to the segmented jax_adjoint path fine; only an explicit request to
        # differentiate the events solve via the stable discrete adjoint is the
        # error, which the runtime trace below reports. The segments take the
        # integrator's solver (persistent_newton included) through
        # configured_solver, but build no coloured Jacobian.
        if integrator.colored_jacobian is True:
            raise ValueError(
                "colored_jacobian=True is not supported with events=; the located-event "
                "solve builds no coloured Jacobian. Drop it."
            )

    # forward_fast is the lean non-AD forward integrator: no diffrax adjoint /
    # optimistix / lineax machinery, so the result is NOT differentiable and it
    # needs concrete inputs to build its colored-Jacobian pattern once.
    if forward_fast:
        if balance:
            raise ValueError(
                "forward_fast cannot integrate the boundary fluxes (balance=True): its "
                "hand-rolled ESDIRK carries the states only. Drop one; the default solve "
                "takes balance=True."
            )
        if events is not None:
            raise ValueError(
                "forward_fast is not supported with events=; the located-event "
                "solve manages its own integrator. Drop one."
            )
        if gradient == "stable_adjoint":
            raise ValueError(
                "forward_fast is a non-differentiable forward path; it is "
                f"incompatible with the stable discrete adjoint ({STABLE_REVERSE_DIFF}). "
                "For a reverse-mode gradient use the default solve."
            )
        if any(is_traced(v) for v in (params, y0)):
            raise ValueError(
                "forward_fast requires concrete params/y0 -- it is a non-AD "
                "fast path that is not differentiable and cannot be traced "
                "(no jax.grad / jax.jit). For gradients or jit use the default "
                "solve (which routes through the differentiable diffrax path)."
            )
        # forward_fast runs its own hand-rolled ESDIRK (Kvaerno3 with an
        # internal colored Jacobian and the diffrax default step growth) and
        # threads only rtol / atol / max_steps. The integrator's solver / order
        # / factormax / dtmax / colored_jacobian knobs cannot reach it, so a
        # *non-default* value would be silently dropped -- reject it instead,
        # mirroring the events= path. (max_steps IS honoured, so it stays
        # tunable; a value left at its default signals no intent to deviate.)
        default = IntegratorConfig()
        dropped = [
            name
            for name in (
                "solver",
                "order",
                "factormax",
                "dtmax",
                "colored_jacobian",
                "persistent_newton",
            )
            if getattr(integrator, name) != getattr(default, name)
        ]
        if dropped:
            raise ValueError(
                "forward_fast cannot honour integrator "
                f"{' / '.join(dropped)}: it runs its own hand-rolled ESDIRK "
                "(Kvaerno3 with an internal colored Jacobian and the diffrax "
                "default step growth) and threads only rtol / atol / max_steps. "
                "Drop the non-default integrator setting(s), or use the default "
                "solve (which honours them)."
            )


def _run_one_time_guards(self, t0, params, y0):
    """One-time, concrete recycle diagnostics + map-constancy caching.

    Skipped under tracing (``params``/``y0`` are JAX tracers). Runs the
    affinity / sweep-convergence warnings once per plant, and probes whether
    the recycle concentration map ``M`` and flow map ``A`` are
    state-independent (so they can be cached once per solve). Only warns;
    never blocks the solve.

    The affinity check confirms the recycle-flow solve is self-consistent
    (every flow rule affine in the recycle flows). LIMITATION: it probes
    affinity only at ``(t0, y0)``. A unit with a piecewise-linear flow rule --
    a ThresholdSplitter (influent bypass) or a StorageTank level-gated bypass
    -- that is on one side of its kink at t0 but crosses it *later* in a
    dynamic run is NOT caught: ``_resolve_flows`` then linearizes across the
    kink at that time with no warning. The resolved flows stay exact only
    while every unit remains in the affine regime it occupied at t0.
    (Re-probing at sampled times would close this; deferred as a known
    limitation -- see issue #255.)
    """
    if not any(is_traced(v) for v in (params, y0)):
        self._recycle._refuse_closed_loops(jnp.asarray(t0), params, self._split_state(y0))
        if not self._flow_affinity_checked:
            self._flow_affinity_checked = True
            self._recycle._resolve_flows(
                jnp.asarray(t0),
                params,
                states=self._split_state(y0),
                check_affine=True,
            )
        # Companion diagnostic: does the fixed-pass recycle concentration
        # sweep converge at recycle_passes? (warns once, never blocks.)
        if not self._recycle_convergence_checked:
            self._recycle_convergence_checked = True
            self._recycle._check_recycle_convergence(jnp.asarray(t0), self._split_state(y0), params)
        # Is the recycle affine map M state-independent? If so, it can be
        # precomputed once per solve and reused -- a large per-RHS saving.
        if self._recycle._recycle_map_constant is None:
            self._recycle._check_recycle_map_constant(jnp.asarray(t0), y0, params)
        # Is the recycle *flow* map A state-independent? If so it is cached
        # once per solve too, skipping the per-RHS flow probe.
        if self._recycle._flow_map_constant is None:
            self._recycle._check_flow_map_constant(jnp.asarray(t0), y0, params)
        # (The colored backward Jacobian builder is derived in the
        # stable_adjoint branch below, only when that path is actually taken,
        # so a forward jax_adjoint solve never builds it.)


def _finalize_solution(self, ts, ys, *, params, time_factor, time_unit, events_log=None, flux=None):
    """Wrap a solved ``(ts, ys)`` pair into a :class:`PlantSolution`.

    Rescales the native solver times back to the caller's requested unit
    (``time_factor``, native -> requested) and tags the requested unit so the
    solution reports its times in it. Shared by every solve-dispatch path so the
    rescale + construction lives in one place rather than being repeated apiece.
    The solution keeps ``params``, the full vector the solve ran with, so what
    is read from it later is read at those parameters.
    """
    boundary_flux = None
    if flux is not None:  # the integrated boundary fluxes follow the states
        ys, values = split_quadrature(ys, flux.size)
        boundary_flux = BoundaryFlux(values, flux)
    check_plant_minerals(self, "plant solve", ts, ys, params)
    if time_factor != 1.0:
        ts = ts / time_factor  # native -> requested unit
    return PlantSolution(
        t=ts,
        state=ys,
        plant=solved_copy(self),
        events_log=events_log,
        _requested_time_unit=time_unit,
        params=params,
        boundary_flux=boundary_flux,
    )


def _solve_stable_adjoint(
    self,
    t0,
    t1,
    t_eval,
    params,
    y0,
    *,
    rtol,
    atol,
    solver,
    factormax,
    colored_jacobian,
    order,
    adjoint,
    dtmax,
    event,
    adjoint_max_steps,
    adjoint_low_memory,
    time_factor,
    time_unit,
):
    """The cap-free reverse-mode discrete-adjoint solve (the internal ``"stable_adjoint"`` route).

    A robust adaptive ESDIRK forward paired with the per-step transposed-solve
    discrete adjoint over the saved trajectory, which stays finite at any step
    size. ``solve`` routes here only under reverse-mode differentiation, so
    it runs uncached: the ``custom_vjp`` composes with the enclosing pass.
    """
    if adjoint is not None or dtmax is not None:
        raise ValueError(
            f"The stable discrete adjoint ({STABLE_REVERSE_DIFF}) forms its own "
            "discrete adjoint and controls its own steps; do not also pass "
            "adjoint= or dtmax=."
        )
    if event is not None:
        raise ValueError(
            "event= (e.g. a steady-state terminating event) is only "
            "supported on the forward path that differentiates through the "
            f"solve ({FORWARD_THROUGH_SOLVE_DIFF} or {THROUGH_SOLVE_DIFF})."
        )
    # solver=/order=/factormax= ARE supported here: the discrete adjoint
    # builds its backward from the forward solver's Butcher tableau
    # generically (any ESDIRK with a tableau -- the 4-stage Kvaerno3 of the
    # default order=3, or the 7-stage Kvaerno5 of order=5), and factormax
    # caps the per-step growth of its PID controller, exactly as on the
    # forward path. A non-ESDIRK solver raises a clear error from the
    # tableau extraction. ``solver=None`` builds the canonical solver of
    # the integrator's ``order``.
    # Cap-free reverse-mode gradient through the stiff plant solve: the
    # forward is a robust adaptive ESDIRK solve and the reverse is the
    # per-step transposed-solve discrete adjoint over the saved trajectory,
    # which stays finite at any step size. ``solve`` routes here only under
    # reverse-mode differentiation (params or y0 traced), so the adjoint's
    # ``custom_vjp`` is traced directly into the outer computation -- routing
    # it through an inner ``jax.jit`` would not compose with the outer
    # reverse-mode pass -- and an enclosing ``jax.jit`` amortizes the compile.
    # The recycle probe is still hoisted via the cached-map primal RHS, and
    # the colored backward Jacobian builder is used when requested. The
    # discrete-adjoint backward scan walks a saved trajectory whose length is
    # adjoint_max_steps; the forward solve must also fit in that buffer, so
    # this single budget serves both roles here. ``solve`` passes the smaller
    # of the integrator's max_steps and DifferentiationConfig.adjoint_max_steps
    # (stable_adjoint_step_budget), so both limits hold.
    jac_builder = _stable_jacobian_builder(self, y0, t0, rtol, atol, colored_jacobian)
    with friendly_solve_errors(what="plant solve"):
        ys = self._esdirk_stable_adjoint(
            y0,
            params,
            t0,
            t1,
            t_eval,
            rtol=rtol,
            atol=atol,
            max_steps=adjoint_max_steps,
            jacobian_builder=jac_builder,
            solver=solver,
            factormax=factormax,
            order=order,
            low_memory=adjoint_low_memory,
        )
    if t_eval is None:
        ts = jnp.asarray([t1])
        ys = ys[None, :]
    else:
        ts = jnp.asarray(t_eval)
    return self._finalize_solution(
        ts, ys, params=params, time_factor=time_factor, time_unit=time_unit
    )


def _solve_stable_segments(
    self,
    window,
    events,
    report,
    *,
    colored_jacobian,
    adjoint_max_steps,
    adjoint_low_memory,
    **options,
):
    """The stable discrete adjoint of a solve with time events
    (:func:`~aquakin.integrate.segmented_adjoint.segmented_adjoint_solve`).

    ``window`` is the solve's ``(t0, t1, t_eval, params, y0)`` and ``report`` what it
    reports in; the keywords are :func:`_solve_stable_adjoint`'s.
    """
    t0, t1, t_eval, params, y0 = window
    rtol, atol = options["rtol"], options["atol"]
    with friendly_solve_errors(what="plant solve"):
        ys = self._esdirk_stable_adjoint(
            y0,
            params,
            t0,
            t1,
            t_eval,
            events=events,
            jacobian_builder=_stable_jacobian_builder(self, y0, t0, rtol, atol, colored_jacobian),
            max_steps=adjoint_max_steps,
            low_memory=adjoint_low_memory,
            **options,
        )
    schedule = TimeSchedule.of(events, t0, t1)
    log = [
        (t / report.time_factor, ev.name or "event")
        for t, due in zip(schedule.edges, schedule.firing, strict=False)
        for ev in due
    ]
    return self._finalize_solution(
        jnp.asarray([t1] if t_eval is None else t_eval),
        ys[None, :] if t_eval is None else ys,
        params=params,
        time_factor=report.time_factor,
        time_unit=report.time_unit,
        events_log=log,
    )


def _stable_jacobian_builder(self, y0, t0, rtol, atol, colored_jacobian):
    """The backward ``df/dy`` builder of the discrete adjoint: colored, or ``None`` (dense).

    ``colored_jacobian`` colors the per-step ``df/dy`` Jacobian build in the
    BACKWARD pass (its dominant cost), exact (machine precision) against dense.
    It is enabled deterministically by plant SIZE (the reliable signal -- see
    ``_COLORED_MIN_STATES``), not a build-time benchmark, so no
    concrete probe solve is needed: the builder is derived from the plant's
    default operating point and so builds even under the gradient's own trace.
    ``True`` forces it on (any size), ``"auto"`` enables it past the size gate
    (:func:`_auto_colored`, the same gate
    :meth:`colored_jacobian_decision` reports), ``False`` never colors. A
    builder whose guard failed is not used.

    The discrete adjoint's own *forward* pass is not coloured here, although
    ``esdirk_adjoint_solve`` accepts a ``forward_root_finder`` (the manager's
    ColoredVeryChord for the autonomized RHS): unlike the coloured backward,
    which feeds ``J`` directly into the transposed solve (exact on a superset
    pattern), a coloured forward feeds ``J`` into an iterative chord whose
    convergence point can move with round-off in ``J``, so the gradient's
    forward pass stays the dense one.
    """
    want_colored = wants_colored_jacobian(
        colored_jacobian, int(y0.shape[0]), self._COLORED_MIN_STATES
    )
    if want_colored and self._colored._adjoint_builder is None:
        self._colored.adjoint_jacobian_builder(t0, rtol, atol, y0=y0)
    cab = self._colored._adjoint_builder
    if want_colored and cab is not None and cab[2]:  # built + guard ok
        return cab[0]
    return None


def _solve_forward_fast(
    self,
    t0,
    t1,
    t_eval,
    params,
    y0,
    *,
    rtol,
    atol,
    max_steps,
    time_factor,
    time_unit,
):
    """The lean non-AD forward integrator (``forward_fast=True``).

    Returns the :class:`PlantSolution` on success, or ``None`` when the
    colored-Jacobian start-state guard fails (after warning) so the caller
    falls back to the differentiable diffrax forward path.
    """
    # Forward-fast: the lean non-AD integrator (no diffrax adjoint / optimistix
    # / lineax). It needs the colored-Jacobian pattern (for a cheap per-step
    # Jacobian); build + guard it, and fall back to the diffrax path if the
    # guard fails. Concrete-only (validated above). Its compiled solve is
    # cached per instance like the diffrax path.
    rf = self._colored.forward_root_finder(t0, y0, params, rtol, atol)
    if rf is not None:
        te = t_eval if t_eval is not None else jnp.asarray([float(t1)])
        # The span and save times are runtime arguments, so the key holds only
        # the save grid's length and the settings: a new window compiles nothing.
        fkey = (
            "forward_fast",
            tuple(te.shape),
            concrete_settings_key(rtol, atol, None, None, max_steps),
            self._recycle._recycle_map_constant,
        )
        jitted = self._solve_cache.get("jit", fkey)
        if jitted is None:
            jitted = self._build_jitted_forward_fast(rf, rtol=rtol, atol=atol, max_steps=max_steps)
            self._solve_cache.put("jit", fkey, jitted)
        with friendly_solve_errors(what="plant forward_fast solve"):
            ts, ys, result = jitted(y0, params, jnp.asarray(t0), jnp.asarray(t1), te)
            ts, ys = check_solve_result(
                result,
                (ts, ys),
                max_steps=max_steps,
                what="plant forward_fast solve",
                diagnose=collapse_diagnoser(self, params, rtol),
            )
        return self._finalize_solution(
            ts, ys, params=params, time_factor=time_factor, time_unit=time_unit
        )
    warnings.warn(
        "forward_fast: the colored-Jacobian start-state guard failed; "
        "falling back to the diffrax forward path for this plant.",
        RuntimeWarning,
        stacklevel=2,
    )


def _solve_jax_adjoint(
    self,
    t0,
    t1,
    t_eval,
    params,
    y0,
    *,
    rtol,
    atol,
    event,
    adjoint,
    dtmax,
    max_steps,
    progress_meter,
    solver,
    factormax,
    order,
    colored_jacobian,
    report,
):
    """The diffrax solve (the internal ``"jax_adjoint"`` route) -- the default path.

    Runs the plant under the standard diffrax integrator: a plain concrete
    forward integration, or -- when wrapped in ``jax.grad`` / ``jacfwd`` --
    differentiation *through* the solve via ``adjoint`` (reverse or forward
    mode). Distinct from the augmented ``[y; S]`` variational solve, which is
    a separate method (:meth:`solve_sensitivity`). Supports an optional colored
    per-step implicit Jacobian. The compiled solve is cached per instance and
    reused across repeat solves; an event-terminated or traced call bypasses
    the cache. ``report`` (a :class:`_Report`) is how the result reports its
    times and, with ``balance=True``, the boundary fluxes the solve integrates.
    """
    # The compiled solve is cached per instance
    # and reused across repeat solves of this plant (see ``_jit_cache``). An
    # event-terminated solve (e.g. run_to_steady_state) is not cached -- the
    # event closure varies and that path is run once -- and a traced call
    # (settings key None) bypasses the cache. Caching does not change the
    # first solve; it only avoids recompiling on subsequent ones.
    # Colored-AD Jacobian: reconfigure the solver to materialise the per-step
    # implicit Jacobian by sparse column compression (a large saving on the
    # dense flowsheet Jacobian). Built+guarded once per plant; falls back to
    # the dense solver if the start-state guard fails or it can't be built
    # (a first traced solve). Numerically identical when the pattern is a
    # superset, so it composes with solver=/factormax= and the cached map.
    # ``"auto"`` colours the forward of a plant of at least
    # ``_COLORED_MIN_STATES`` states, the backward's gate: the coloured
    # forward gives the dense trajectory (bit for bit on BSM1 and BSM2, to
    # round-off where the step controller amplifies it) and repays its one-time
    # build within the first solve on the recycle plants. ``True`` forces it,
    # ``False`` never colours; either way the solve keeps its own ``order`` and
    # Newton tolerances.
    colored_forward = wants_colored_jacobian(
        colored_jacobian, int(y0.shape[0]), self._COLORED_MIN_STATES
    )
    # The caller's solver is keyed by value (``solver_cache_key``): two solvers
    # of one class with different settings compile apart, while a fresh one
    # equal to an earlier one shares its program. It is keyed before colouring
    # replaces it: the coloured root finder is the plant's own (keyed below by
    # ``colored_active``), and its arrays need not be read into the key.
    solver_key = solver_cache_key(solver)
    if colored_forward:
        solver = self._colored.jacobian_solver(solver, t0, y0, params, rtol, atol, order=order)
    colored_active = (
        colored_forward
        and self._colored.forward_root_finder(t0, y0, params, rtol, atol) is not None
    )

    settings = concrete_settings_key(rtol, atol, adjoint, dtmax, max_steps)
    # The span and save times are runtime arguments of the compiled solve, so
    # the key holds only the save grid's length: a new window compiles nothing.
    grid = None if t_eval is None else tuple(t_eval.shape)
    # The recycle-map reuse flags are part of the compiled solve (they select
    # the cached-M / cached-MT code path). They are set once per instance
    # before the first build, so they are constant for a given plant -- keying
    # on them only guards the rare case where the very first solve was traced
    # (flags still None) and a later concrete solve sets them.
    recycle_key = self._recycle.cache_flags()
    # A progress meter is a one-off diagnostic (and carries host state), so it
    # bypasses the compiled-solve cache rather than being keyed into it.
    cache_key = (
        None
        if (settings is None or event is not None or progress_meter is not None)
        else (
            "forward",
            grid,
            settings,
            solver_key,
            factormax,
            recycle_key,
            colored_active,
            order,
            report.flux is not None,
        )
    )
    jitted = self._solve_cache.get("jit", cache_key)
    if jitted is None:
        jitted = self._build_jitted_solve(
            event=event,
            settings=_DiffraxSettings(
                rtol=rtol,
                atol=atol,
                adjoint=adjoint,
                dtmax=dtmax,
                max_steps=max_steps,
                progress_meter=progress_meter,
                solver=solver,
                factormax=factormax,
                order=order,
            ),
            flux=report.flux,
        )
        if cache_key is not None:
            # An adjoint keyed by identity (see _adjoint_key) is kept alive with it.
            self._solve_cache.put("jit", cache_key, jitted, adjoint)

    with friendly_solve_errors(what="plant solve"):
        ts, ys, result = jitted(y0, params, None, jnp.asarray(t0), jnp.asarray(t1), t_eval)
        ts, ys = check_solve_result(
            result,
            (ts, ys),
            max_steps=max_steps,
            what="plant solve",
            diagnose=collapse_diagnoser(self, params, rtol),
        )
    return self._finalize_solution(
        ts,
        ys,
        params=params,
        time_factor=report.time_factor,
        time_unit=report.time_unit,
        flux=report.flux,
    )


def _solve_with_events(
    self,
    t0,
    t1,
    t_eval,
    params,
    y0,
    events,
    *,
    rtol,
    atol,
    dtmax,
    adjoint,
    max_steps,
    report,
    order=5,
    factormax=None,
    solver=None,
):
    """Run the monolithic plant solve with located events (the ``events=``
    path).

    Hands the assembled plant RHS to the segmented driver
    (:func:`~aquakin.integrate.events.run_segmented`), which splits the solve
    at the event times and applies their resets to the flat plant state between
    segments. Every segment runs one compiled solve whose bounds, save grid,
    initial state, parameters and recycle maps are runtime arguments; it is kept
    in the per-instance ``_jit_cache`` (:func:`_event_segment_solver`), so a
    repeat solve of the same plant and settings compiles nothing. With only time
    events nothing depends on a concrete value, so the solve differentiates and
    traces under ``jax.jit``.

    The state-invariant recycle maps are built once per solve (from ``params``,
    so a time-event gradient still flows through them) at ``(t0, y0)`` and
    reused by every segment -- the same per-RHS saving the forward solve gets;
    ``None`` (the probe path) when a map is state-coupled or the constancy check
    has not run. With ``balance=True`` (``report.flux``) each segment also
    integrates the boundary fluxes, which the driver carries across the
    segments (:func:`~aquakin.integrate.events.run_segmented`).
    """
    maps = self._recycle.cached_maps(jnp.asarray(t0), self._split_state(y0), params)
    settings = SegmentSettings(
        rtol=rtol,
        atol=atol,
        max_steps=max_steps,
        dtmax=dtmax,
        adjoint=adjoint,
        order=order,
        factormax=factormax,
        solver=solver,
    )
    solve_segment = self._event_segment_solver(
        settings, events, has_t_eval=t_eval is not None, flux=report.flux
    )

    with friendly_solve_errors(what="plant solve"):
        res = run_segmented(
            solve_segment,
            (maps, params),
            y0,
            params,
            t_span=(t0, t1),
            t_eval=t_eval,
            events=events,
            settings=settings,
        )
    log = res.log
    if report.time_factor != 1.0:  # native -> requested unit
        log = [(t / report.time_factor, name) for t, name in log]
    solution = self._finalize_solution(
        res.ts,
        res.ys,
        params=params,
        time_factor=report.time_factor,
        time_unit=report.time_unit,
        events_log=log,
        flux=report.flux,
    )
    return replace(solution, switch_states=res.ends)


def _event_segment_solver(self, settings, events, *, has_t_eval, flux=None):
    """The compiled one-segment solve of the ``events=`` path, cached per plant.

    Keyed, in ``_jit_cache``, by everything the compiled program depends on:
    the solver settings (``rtol``, the adjoint, ``dtmax``, ``max_steps``,
    ``order``, ``factormax``, the solver by value), the root-find tolerances,
    whether a ``t_eval`` grid is reported, the state events located in-solve
    (:func:`~aquakin.integrate.events.segment_signature`) and the recycle
    map-constancy verdicts the RHS is specialised on. The segment bounds, the
    grid, ``y0``, ``params``, ``atol`` (scaled off ``y0`` by default) and the
    maps are runtime arguments, so they are not keyed (JAX's own cache covers
    their shapes); the plant's units, wiring and conditions are fixed for the
    life of the cache, which :meth:`_structure_changed` and the condition
    mutators drop.

    Parameters
    ----------
    settings : SegmentSettings
        The integrator settings of the solve.
    events : sequence of Event
        The (native-time) events of the solve.
    has_t_eval : bool
        Whether the solve reports a ``t_eval`` grid.
    flux : FluxLayout, optional
        The boundary fluxes each segment integrates (``balance=True``), or
        ``None``.

    Returns
    -------
    callable
        The jitted ``solve_segment`` from
        :func:`~aquakin.integrate.events.build_segment_solver`.
    """
    key = settings.cache_key()
    if key is not None:
        key = (
            "events",
            key,
            has_t_eval,
            segment_signature(events),
            self._recycle.cache_flags(),
            flux is not None,
        )
        cached = self._solve_cache.get("jit", key)
        if cached is not None:
            return cached[0]

    def rhs_with_maps(ctx):
        # The context is the solve's (maps, params): the params place the
        # switches of the expressions of time.
        maps, params = ctx
        rhs = sampled_rhs(self, self._recycle.rhs_with_maps(maps), params)
        if flux is None:
            return rhs
        return Quadrature(rhs, flux_integrand(self, maps), flux.size)

    solve_segment = build_segment_solver(
        rhs_with_maps, settings, root_events_of(events), has_t_eval=has_t_eval
    )
    if key is not None:
        # An adjoint keyed by identity (see _adjoint_key) is kept alive with the
        # entry so its id cannot be reused by another object while it exists.
        self._solve_cache.put("jit", key, (solve_segment, settings.adjoint))
    return solve_segment


def _build_jitted_solve(self, *, event, settings, flux=None):
    """Build the jit-compiled forward solve for one set of solver settings.

    The returned solve closes over the (static) plant RHS and the solver
    settings; ``y0``, ``params``, the span ``t0`` / ``t1`` and ``t_eval`` are
    its runtime arguments (:func:`~aquakin.integrate._solver.jitted_span_solve`,
    called as ``solve(y0, params, None, t0, t1, t_eval)``: the plant has no
    condition arrays). So the same compiled solve serves any parameter or
    initial-state vector, any time window and any save grid of the same length:
    a parameter sweep, or a run solved window by window.

    When the recycle affine map ``M`` is state-independent
    (:meth:`_check_recycle_map_constant`), it is computed **once** per solve
    from the runtime ``params`` (so the gradient still flows and a parameter
    sweep stays correct) and passed into every RHS call as ``recycle_map=``,
    collapsing the per-RHS recycle resolution from ``n_recycle_edges + 1``
    sweeps to one. Bit-identical to probing it every call.

    ``settings`` (:class:`_DiffraxSettings`) are passed to the diffrax solve as
    they are. With ``flux`` (``balance=True``) the solve also integrates the
    boundary fluxes, from the same cached maps, after the states.
    """
    kw: dict[str, Any] = dict(vars(settings), event=event)

    def run(y0, params, _no_conditions, t0, t1, saveat):
        # The maps are built inside the compiled solve's own trace, from its
        # runtime ``t0``: an array made at build time would be a tracer when the
        # build runs inside an outer ``jax.jit`` / ``jacfwd``, and the cached
        # solve would carry it into every later trace.
        rhs, maps = self._recycle.cached_rhs(t0, self._split_state(y0), params)
        rhs = sampled_rhs(self, rhs, params)
        if flux is not None:
            rhs = Quadrature(rhs, flux_integrand(self, maps), flux.size)
        return _run_diffeqsolve(rhs, t0=t0, t1=t1, y0=y0, args=params, saveat=saveat, **kw)

    return jitted_span_solve(run)


@dataclass(frozen=True)
class _DiffraxSettings:
    """The settings the plant's compiled diffrax solve passes to
    :func:`~aquakin.integrate._solver._run_diffeqsolve` as they are."""

    rtol: Any
    atol: Any
    adjoint: Any
    dtmax: Any
    max_steps: int
    progress_meter: Any = None
    solver: Any = None
    factormax: Any = None
    order: int = 5


def _build_jitted_forward_fast(self, root_finder, *, rtol, atol, max_steps):
    """Build the lean non-AD forward solve for one set of settings.

    Wraps :func:`~aquakin.integrate.forward_solve.forward_solve` -- a plain
    ``lax.while_loop`` adaptive ESDIRK with an Anderson-accelerated
    simplified Newton + colored Jacobian + direct ``lu_factor``/``lu_solve``,
    no diffrax adjoint /
    optimistix / lineax. The per-step Jacobian is still colored forward-mode
    AD (the same exact matrix the differentiable path uses), but the solve is
    NOT differentiable. ``y0``, ``params``, the span ``t0`` / ``t1`` and
    ``t_eval`` are runtime arguments, so one compile serves a parameter sweep
    and a run solved window by window; the colored pattern of ``root_finder``
    (built+guarded before this is called) is baked into the closure. The
    recycle map is precomputed once per solve from ``params`` (the cached-M
    path).
    """
    from aquakin.integrate.colored_jacobian import state_jacobian
    from aquakin.integrate.forward_solve import StepControl, forward_solve

    @jax.jit
    def _solve(y0, params, t0, t1, t_eval):
        rhs, _ = self._recycle.cached_rhs(t0, self._split_state(y0), params)
        rhs = sampled_rhs(self, rhs, params)

        ys, result = forward_solve(
            rhs,
            state_jacobian(rhs, root_finder),
            y0,
            params,
            t0,
            t1,
            t_eval,
            rtol=rtol,
            atol=atol,
            control=StepControl(max_steps=max_steps, day=per_day_factor(self)),
        )
        return t_eval, ys, result

    return _solve


def _esdirk_stable_adjoint(
    self, y0, params, t0, t1, t_eval, *, cotangent=None, events=None, **options
):
    """Cap-free reverse-mode plant solve with the cached recycle map hoisted
    out of the backward pass.

    Returns :func:`~aquakin.esdirk_adjoint_solve`'s states, or, given
    ``cotangent``, :func:`~aquakin.esdirk_adjoint_trajectory`'s adjoint
    trajectory of that output; ``options`` are their keyword options (the
    tolerances, the solver and step budget, the backward Jacobian builder).
    Both get the time-dependent plant field and the cached-map primal.

    Caches the state-invariant recycle map once per solve and reuses it on the
    *primal* RHS (the forward solve + every backward stage / df/dy Jacobian),
    so the expensive per-call recycle probe is lifted out of the hot
    reverse-adjoint loop. The plain ``rhs`` -- which recomputes the map from
    ``params`` -- still drives the df/dtheta vjp, so the dM/dtheta term
    (nonzero only for flow-setpoint params) is exact; the gradient is
    bit-identical to probing on every call, just faster.

    The cached map must be ``stop_gradient``'d: it is a params-derived value
    closed over inside the discrete-adjoint custom VJP, and its parameter
    dependence is accounted for by the vjp's ``rhs``, not by this closure.
    When the map is not state-invariant (``_recycle_map_constant`` not True,
    e.g. a scheduled pump) the cache is ``None`` and the primal falls back to
    ``rhs`` (probe per call -- correct, just unoptimised). Shared by the
    cached jit closure and the under-trace gradient path so both optimise.
    """

    def plant_rhs(t, y, args):
        return self._rhs(t, y, args)

    # Steps land on the influent records' samples (read from ``rhs``).
    rhs = sampled_rhs(self, plant_rhs, params)
    # Both cached maps (M and the flow map A) are params-derived values;
    # stop_gradient them before closing over them -- their parameter
    # dependence is the param-vjp's job, which keeps the map-recomputing
    # `rhs` (both maps left None) so a flow-setpoint gradient still captures
    # dM/dtheta and dA/dtheta. The cached primal is used only when M is
    # cached: a constant A alone does not switch it on.
    primal_rhs, (rmap, _) = self._recycle.cached_rhs(
        jnp.asarray(t0), self._split_state(y0), params, stop_gradient=True
    )
    if rmap is None:
        primal_rhs = None

    if events is not None:
        return segmented_adjoint_solve(
            rhs, y0, params, (t0, t1), t_eval, events, primal_rhs=primal_rhs, **options
        )
    fields: dict[str, Any] = dict(time_dependent=True, primal_rhs=primal_rhs, **options)
    if cotangent is None:
        return esdirk_adjoint_solve(rhs, y0, params, (t0, t1), t_eval, **fields)
    return esdirk_adjoint_trajectory(rhs, y0, params, (t0, t1), t_eval, cotangent, **fields)
