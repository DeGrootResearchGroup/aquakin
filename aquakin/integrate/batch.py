"""Batch (0-D) reactor: integrate chemistry at a single spatial location."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.conditions import SpatialConditions, refuse_conditions_on_other_scale
from aquakin.core.model import CompiledModel
from aquakin.integrate._common import (
    ExportableSolutionMixin,
    GradientCheckMixin,
    PlottableSolutionMixin,
    _HasNamedSpecies,
    cached_jitted_solver,
    friendly_solve_errors,
    init_solver_settings,
    make_chemistry_rhs,
    reactor_settings_key,
    require_increasing_t_span,
    resolve_state_atol,
    solve_chemistry,
    to_native_time,
    validate_C0_params,
    validate_t_eval,
)
from aquakin.integrate._config import ScaleCheckedConditions, SolverSettings, _clone_reactor
from aquakin.integrate._solver import (
    SampledCallable,
    check_solve_result,
    init_atol,
    jitted_span_solve,
    names_moved_settings,
    native_time_factor,
    sample_times,
    state_scaled_atol,
    warn_if_dtmax_not_rescaled,
)
from aquakin.integrate.collapse import diagnose_collapse, process_sensitivity
from aquakin.integrate.events import (
    Event,
    SegmentSettings,
    build_segment_solver,
    events_to_native_time,
    root_events_of,
    run_segmented,
    segment_signature,
)
from aquakin.integrate.forward_sensitivity import (
    ForwardSensitivityMixin,
    SensitivityConfig,
    prepare_sensitivity,
    sensitivity_request,
)
from aquakin.integrate.mineral_check import check_local
from aquakin.integrate.run_protocol import Dose, as_events
from aquakin.integrate.varying_conditions import (
    BoundConditions,
    VaryingConditions,
    bind_conditions,
    outside_records,
)


@dataclass
class BatchSolution(_HasNamedSpecies, PlottableSolutionMixin, ExportableSolutionMixin):
    """
    Solution returned by :meth:`BatchReactor.solve`.

    Attributes
    ----------
    t : jnp.ndarray
        Times at which the solution was recorded, shape ``(n_t,)``.
    C : jnp.ndarray
        Concentration trajectory, shape ``(n_t, n_species)``. This is the raw
        integrated state. If the model sets ``clip_negative_states`` (every
        shipped model does), individual entries may be **small transient
        negatives**: the ``max(C, 0)`` clamp is applied only when evaluating the
        reaction rates (and state-derived conditions such as pH), not to the
        saved state, so the rates were computed on the clamped values while the
        trajectory keeps the raw ones. These negatives are a normal numerical
        transient of a stiff solve, not a solver or model error; clip them
        yourself (``jnp.maximum(sol.C, 0.0)``) for display if needed.
    model : CompiledModel
        The model that produced this solution. Retained so that the
        inherited :meth:`C_named` can look up species by name.
    events_log : list of (float, str), optional
        When the solve used ``events=``, the fired events in order as
        ``(time, name)`` -- the audit trail of switch times. ``None`` for a plain
        solve.
    """

    t: jnp.ndarray
    C: jnp.ndarray
    model: CompiledModel
    events_log: list | None = None


class BatchReactor(GradientCheckMixin, ForwardSensitivityMixin, ScaleCheckedConditions):
    """
    Stateless 0-D (batch) reactor.

    Parameters
    ----------
    model : CompiledModel
        Compiled reaction model.
    conditions : SpatialConditions or VaryingConditions
        Condition fields. For a batch reactor only the single location
        ``loc_idx=0`` is used. A :class:`~aquakin.VaryingConditions` gives
        conditions that vary in time over the run (a pH record, a temperature
        ramp).
    settings : SolverSettings, optional
        Tolerances and solver configuration. Its fields, as this reactor uses
        them:

        - ``rtol`` -- relative tolerance for the ODE solver.
        - ``atol`` -- absolute tolerance. If an array, it must have shape
          ``(n_species,)`` and gives a per-species tolerance. Useful when some
          species (e.g. radical intermediates) sit several orders of magnitude
          below the bulk concentrations.
        - ``integrator`` -- integrator / step-size configuration (ESDIRK
          ``order``, ``factormax``, ``dtmax``, ``max_steps``, an explicit
          ``solver``). The default is the fast stack (Kvaerno3 + capped step
          growth). ``dtmax`` is always in the model's **native** time unit (the
          unit of its rate constants -- seconds for ozone/UV, days for
          ASM/ADM/WATS), independent of any ``time_unit=`` passed to
          :meth:`solve`.
        - ``diff`` -- autodiff configuration. ``mode="reverse"`` (default)
          differentiates the solve with ``RecursiveCheckpointAdjoint``: a bare
          ``solve`` under ``jax.grad`` has no stable reverse adjoint, so
          ``method`` is ignored for reverse mode here (:func:`aquakin.calibrate`
          with ``method="stable"`` fits through the cap-free discrete adjoint
          instead of calling ``solve``). ``mode="forward",
          method="through_solve"`` builds a forward-capable ``DirectAdjoint`` so
          ``jax.jvp`` / ``jax.jacfwd`` flow through the solve; ``mode="forward",
          method="stable"`` is the augmented ``solve_sensitivity`` path
          (cap-free).

    Notes
    -----
    **Differentiating a stiff solve.** A reverse-mode gradient (``jax.grad`` /
    ``jax.jacrev``) taken directly through ``solve`` on a stiff model
    (ASM / ADM / WATS) returns **silent** ``NaN`` / ``Inf`` when ``dtmax`` is
    uncapped -- the backward accumulation overflows (see ``dtmax`` above). No
    exception is raised, so the non-finite gradient flows into an optimizer as
    garbage and the fit never converges with no indication why. :func:`aquakin.calibrate`
    and :func:`aquakin.sensitivity` guard this (``check_finite=True``), but a
    hand-rolled loss + optimizer through ``solve`` is exposed. The remedies, in
    order of convenience:

    - build the reactor with a ``dtmax`` cap
      (``settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(dtmax=...))``,
      the simplest fix);
    - differentiate in **forward mode** (``jax.jacfwd`` through a reactor built
      with ``settings=aquakin.SolverSettings(diff=aquakin.DifferentiationConfig(
      mode="forward", method="through_solve"))``), finite at any step;
    - use :func:`aquakin.calibrate` (cap-free with
      ``diff=aquakin.DifferentiationConfig(method="stable")``) or
      :func:`aquakin.sensitivity` (with
      ``diff=aquakin.DifferentiationConfig(mode="forward")``), which handle it
      internally;
    - guard your own gradient with :meth:`check_gradient_finite`
      (``g = reactor.check_gradient_finite(jax.grad(loss)(params))``), which
      raises an actionable error instead of returning silent ``NaN``.
    """

    _takes_varying_conditions = True

    @names_moved_settings
    def __init__(
        self,
        model: CompiledModel,
        conditions: SpatialConditions | VaryingConditions,
        *,
        settings: SolverSettings = SolverSettings(),
    ) -> None:
        conditions.validate_required(model.conditions_required)
        init_solver_settings(self, model, settings)
        self.conditions = conditions
        init_atol(self, settings.atol, partial(resolve_state_atol, model), state_scaled=True)
        # The forward-sensitivity solves' compile cache (the plain solve uses the
        # shared cache, :func:`cached_jitted_solver`).
        self._sens_jit_cache: dict = {}
        # The unit ``t`` has in varying conditions when a solve names none;
        # ``None`` is the model's (:meth:`with_inlet_clock`).
        self._condition_clock: str | None = None

    def with_inlet_clock(self, time_unit: str) -> BatchReactor:
        """A copy whose varying conditions read ``t`` in ``time_unit`` when a solve
        names no unit (:class:`~aquakin.integrate._config.InletClockReactor`):
        what a fit, which solves in native time, runs."""
        return _clone_reactor(self, _condition_clock=time_unit)

    def _bound_conditions(self, conditions, span, time_factor: float | None) -> BoundConditions:
        """The conditions of a call over the native ``span``, on the clock of a
        call whose unit is ``time_factor`` native ones (``None``: it names none)."""
        active = self._active_conditions(conditions)
        if not isinstance(active, VaryingConditions):
            return bind_conditions(active)
        active.validate_required(self.model.conditions_required)
        if time_factor is None:
            time_factor = native_time_factor(self.model.time_unit, self._condition_clock)
        t0, t1 = (float(t) / time_factor for t in span)
        # An expression's values are known only now, and must be read outside any
        # trace the solve runs in (a fit's), where they could not be checked.
        with jax.ensure_compile_time_eval():
            for t in np.linspace(t0, t1, 9):
                refuse_conditions_on_other_scale(
                    self.model.condition_units, active.at(t), type(self).__name__
                )
        for name, (first, last) in outside_records(active, t0, t1).items():
            warnings.warn(
                f"the record of condition '{name}' covers t = {first:g} to {last:g}, but the "
                f"solve runs from {t0:g} to {t1:g}: outside it the condition holds its first or "
                "last value. Check that the record is in the unit of the solve's times.",
                RuntimeWarning,
                stacklevel=3,
            )
        return bind_conditions(active, time_factor)

    def solve(
        self,
        C0: jnp.ndarray,
        t_span: tuple[float, float],
        t_eval: jnp.ndarray | None = None,
        *,
        params: jnp.ndarray | None = None,
        conditions: SpatialConditions | VaryingConditions | None = None,
        time_unit: str | None = None,
        events: Sequence[Event | Dose] | None = None,
    ) -> BatchSolution:
        """
        Integrate the reaction model over a time span.

        Parameters
        ----------
        C0 : jnp.ndarray
            Initial concentration vector, shape ``(n_species,)``.
        t_span : tuple of float
            ``(t_start, t_end)`` integration interval, in the model's time unit
            unless ``time_unit`` is given. The required second positional argument
            (``solve(C0, (0.0, 600.0))``).
        t_eval : jnp.ndarray, optional
            Time points at which to record solution. If ``None`` the solver
            returns endpoints only.
        params : jnp.ndarray, optional, keyword-only
            Rate constant vector, shape ``(n_params,)``. Defaults to
            ``model.default_parameters()`` -- pass it (as a keyword) only to
            override rate constants (e.g. a what-if run; see
            ``model.parameter_values``). Keyword-only so a positional ``t_span``
            tuple can never land in it.
        conditions : SpatialConditions, optional
            Override the conditions stored on the reactor for this call. Used
            by :func:`aquakin.sensitivity` to differentiate through condition
            fields without mutating the reactor.
        time_unit : str, optional
            The time unit ``t_span`` / ``t_eval`` are expressed in (``"s"``,
            ``"min"``, ``"h"``, ``"d"``). aquakin has no global time unit -- the
            native unit is set by the model's rate constants
            (``model.time_unit``: seconds for ozone/UV, days for ASM/ADM/WATS).
            Pass ``time_unit`` to work in a different unit: the input times are
            converted into the native unit for the solve (rate constants
            unchanged) and the returned ``solution.t`` is reported back in
            ``time_unit`` (with ``solution.time_unit`` set to it). Default
            ``None`` uses the model's native unit. Raises if the model's own
            time unit is undeclared (``model.time_unit is None``), since there
            is then no native unit to convert to. ``dtmax`` stays in the native
            unit, and a ``UserWarning`` says so when both are set.
        events : sequence of Event or Dose, optional
            Located discontinuities (on/off switches, SBR phases, level limits)
            applied during the solve. Each :class:`~aquakin.Event` fires at a
            known time (``at_times=``) or when a state ``cond_fn`` crosses zero,
            and may reset the state (``apply=``) or terminate the solve
            (``terminal=``). The solve is split into segments at the firings; the
            returned ``solution.events_log`` records them. Time-only events keep
            ``jax.grad`` finite and the solve traceable under ``jax.jit``
            (static segment boundaries); a state event makes
            the solve a forward simulation (the firing count is data-dependent).
            Event times (``at_times``, the ``t`` passed to ``cond_fn`` /
            ``apply``, and the ``events_log`` times) are in the same unit as
            ``t_span``: ``time_unit`` when given, else the model's native unit.
            See :func:`aquakin.solve_with_events`.

        Returns
        -------
        BatchSolution
        """
        C0 = jnp.asarray(C0)
        params = self.model.default_parameters() if params is None else jnp.asarray(params)
        validate_C0_params(self.model, C0, params)
        if t_span is None:
            raise ValueError("t_span=(t_start, t_end) is required.")

        t_span, t_eval, _time_factor = to_native_time(
            self.model.time_unit, time_unit, t_span, t_eval
        )
        warn_if_dtmax_not_rescaled(self.dtmax, self.model.time_unit, time_unit, _time_factor)
        t0, t1 = require_increasing_t_span(t_span)
        bound = self._bound_conditions(
            conditions, (t0, t1), None if time_unit is None else _time_factor
        )
        condition_arrays, cond_fn = bound.arrays, bound.cond_fn

        def check_minerals(ts, ys):
            grid, fields = bound.on_grid(ts)
            check_local("batch reactor solve", self.model, ts, ys, params, grid, fields)

        if events is not None:
            sol = self._solve_with_events(C0, params, bound, t0, t1, t_eval, events, _time_factor)
            check_minerals(sol.t * _time_factor, sol.C)
            if time_unit is not None:
                sol._requested_time_unit = time_unit
            return sol

        if t_eval is None:
            t_eval_arr = None
            sig = None
        else:
            t_eval_arr = jnp.asarray(t_eval)
            validate_t_eval(t_eval_arr, t0, t1)
            sig = tuple(t_eval_arr.shape)

        # Shared across reactor instances: the same model + settings + call
        # signature (whether there is a t_eval, and its shape) reuses one compiled
        # solver (see cached_jitted_solver); the time span is an argument, so a
        # solve to a new end time compiles nothing. A
        # traced call (solve inside an outer jit/grad) yields a None settings key
        # and bypasses the cache -- it cannot benefit from it anyway.
        settings = reactor_settings_key(self)
        cache_key = (
            None
            if settings is None
            else ("batch", id(self.model), sig, settings, self.atol_reference_scale, bound.key)
        )
        jitted = cached_jitted_solver(
            cache_key,
            lambda: self._build_jitted_solve(cond_fn),
            self.model,
            self.adjoint,
        )

        with friendly_solve_errors(what="batch reactor solve"):
            ts, ys, result = jitted(C0, params, condition_arrays, t0, t1, t_eval_arr)
            ts, ys = check_solve_result(
                result,
                (ts, ys),
                max_steps=self.max_steps,
                what="batch reactor solve",
                diagnose=lambda t, y: diagnose_collapse(
                    [process_sensitivity("", self.model, y, params, cond_fn(condition_arrays)(t))],
                    self.rtol,
                ),
            )
        check_minerals(ts, ys)
        if _time_factor != 1.0:
            ts = ts / _time_factor  # native -> requested unit
        sol = BatchSolution(t=ts, C=ys, model=self.model)
        if time_unit is not None:
            sol._requested_time_unit = time_unit
        return sol

    def _solve_with_events(self, C0, params, bound, t0, t1, t_eval, events, time_factor):
        """Run the event-driven segmented solve (the ``events=`` path).

        Builds the same RHS the plain batch solve uses --
        through the shared :func:`make_chemistry_rhs` factory, so the event path
        and ``solve_chemistry`` cannot drift -- and hands it to the segmented
        driver, which locates the events and applies their resets between
        segments. Every segment runs one compiled solve (parameters, conditions,
        segment bounds and save grid are runtime arguments), shared across
        reactor instances like the plain solve: the cache key is the model, the
        solver settings (with ``atol`` as scaled to this ``C0``, so a start at
        another scale below the reference compiles its own program), whether a
        grid is reported and the state events
        located in-solve (:func:`~aquakin.integrate.events.segment_signature`).
        A traced settings key (a solve under an outer trace) builds it uncached.
        """
        # t0/t1/t_eval are already native; the events are still in the requested
        # unit, so convert copies of them (the caller's Events are not mutated).
        events = as_events(events, self.model.species_index)
        events = events_to_native_time(events, time_factor)

        t_eval_arr = None if t_eval is None else jnp.asarray(t_eval)
        if t_eval_arr is not None:
            validate_t_eval(t_eval_arr, t0, t1)
        has_t_eval = t_eval_arr is not None
        model = self.model

        def make_rhs(ctx):
            ctx_params, ctx_conditions = ctx
            return make_chemistry_rhs(model, ctx_params, cond_fn=bound.cond_fn(ctx_conditions))

        segment_settings = SegmentSettings(
            rtol=self.rtol,
            atol=state_scaled_atol(self.atol, C0, self.atol_reference_scale),
            max_steps=self.max_steps,
            dtmax=self.dtmax,
            adjoint=self.adjoint,
            order=self.order,
            factormax=self.factormax,
            solver=self.solver,
        )
        # Keyed on the segment settings themselves, whose atol is the one scaled
        # to this C0, so a start at another scale never reuses a stale floor.
        settings = segment_settings.cache_key()
        cache_key = (
            None
            if settings is None
            else (
                "batch_events",
                id(self.model),
                settings,
                has_t_eval,
                segment_signature(events),
                bound.key,
            )
        )
        solve_segment = cached_jitted_solver(
            cache_key,
            lambda: build_segment_solver(
                make_rhs, segment_settings, root_events_of(events), has_t_eval=has_t_eval
            ),
            self.model,
            self.adjoint,
        )
        with friendly_solve_errors(what="batch reactor solve"):
            res = run_segmented(
                solve_segment,
                (params, bound.arrays),
                C0,
                params,
                t_span=(t0, t1),
                t_eval=t_eval_arr,
                events=events,
                settings=segment_settings,
            )
        ts = res.ts
        log = res.log
        if time_factor != 1.0:  # native -> requested unit
            ts = ts / time_factor
            log = [(t / time_factor, name) for t, name in log]
        return BatchSolution(t=ts, C=res.ys, model=self.model, events_log=log)

    def solve_sensitivity(
        self,
        C0: jnp.ndarray,
        t_span: tuple[float, float],
        t_eval: jnp.ndarray | None = None,
        *,
        params: jnp.ndarray,
        sens_params,
        conditions: SpatialConditions | VaryingConditions | None = None,
        options: SensitivityConfig = SensitivityConfig(),
    ) -> tuple[BatchSolution, jnp.ndarray]:
        """Solve and return the forward sensitivity ``dC/dtheta`` alongside ``C``.

        Integrates the augmented ``[C; S]`` system (state plus sensitivity) with
        adaptive control over both, so the sensitivity is exact and finite
        without the ``dtmax`` cap that ordinary AD through a stiff solve needs
        (see :mod:`aquakin.integrate.forward_sensitivity`).

        Parameters
        ----------
        C0, t_span, t_eval, conditions
            As for :meth:`solve`.
        params : jnp.ndarray
            Full parameter vector; keyword-only, matching :meth:`solve`.
        sens_params : list of str or int
            Namespaced parameter names (or integer indices into ``params``) to
            differentiate with respect to.
        options : SensitivityConfig, optional
            Tolerances on ``S`` (CVODES defaults: the state's ``rtol`` and
            ``atol / |theta_k|``) and the linear-solve choice: ``shared_factor``
            ``None`` uses the simultaneous corrector for more than one
            sensitivity parameter.

        Returns
        -------
        sol : BatchSolution
            The usual state trajectory (uncapped, exact).
        S : jnp.ndarray
            Sensitivity ``dC/dtheta`` at the saved times, shape
            ``(n_t, n_species, n_sens_params)``.
        """
        C0, params = prepare_sensitivity(self.model, C0, params)
        request = sensitivity_request(self.model, sens_params, options)
        span = require_increasing_t_span(t_span)
        bound = self._bound_conditions(conditions, span, None)
        model = self.model

        def make_f_flat(condition_arrays):
            cond = bound.cond_fn(condition_arrays)

            def f(t, y, p):
                return model.dCdt(y, p, cond(t), 0)

            times = sample_times(cond)
            return f if times is None else SampledCallable(f, times)

        ts, y_traj, S_traj = self._forward_sensitivity_solve(
            make_f_flat,
            C0,
            params,
            bound.arrays,
            request,
            span=span,
            t_eval=t_eval,
            rhs_key=bound.key,
        )
        return BatchSolution(t=ts, C=y_traj, model=model), S_traj

    def _build_jitted_solve(self, cond_fn):
        """Build the jit-compiled solve, ``(C0, params, condition_arrays, t0, t1[,
        t_eval])``: the time span is an argument, so one compile serves every span.
        ``cond_fn(condition_arrays)`` gives the conditions at a time."""
        model = self.model
        atol, reference_scale = self.atol, self.atol_reference_scale
        kw: dict[str, Any] = dict(
            rtol=self.rtol,
            adjoint=self.adjoint,
            dtmax=self.dtmax,
            max_steps=self.max_steps,
            order=self.order,
            factormax=self.factormax,
            solver=self.solver,
        )

        def run(C0, params, condition_arrays, t0, t1, saveat):
            return solve_chemistry(
                model,
                C0,
                params,
                cond_fn=cond_fn(condition_arrays),
                saveat=saveat,
                t0=t0,
                t1=t1,
                atol=state_scaled_atol(atol, C0, reference_scale),
                **kw,
            )

        return jitted_span_solve(run)
