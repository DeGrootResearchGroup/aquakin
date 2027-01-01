"""Non-ideal flow reactors on a line of cells: axial dispersion and tanks in series.

Both reactors solve the method-of-lines system

.. math::

    \\frac{dC_i}{dt} = \\frac{F_{i-1/2} - F_{i+1/2}}{\\Delta x_i}
    + \\mathbf{S}^T r(C_i, p, \\theta_i)

on the finite-volume core of :mod:`aquakin.integrate.finite_volume`: a
transport flux ``F`` at every face, its divergence, and the canonical reaction
term ``model.dCdt`` in every cell. They differ only in the face fluxes.

- :class:`DispersedFlowReactor` -- advection with axial dispersion, the
  limited second-order scheme, a Danckwerts inlet and a zero-gradient outlet;
- :class:`TanksInSeries` -- first-order upwind advection with no dispersion
  on ``N`` equal cells, which is exactly ``N`` equal stirred tanks in series.

The inlet concentration of each species is a number or an expression of time
(the language of :func:`aquakin.core.time_expr.compile_time_expression`), read
on the model's own clock, or on the clock of a solve's ``time_unit=``.
"""

from __future__ import annotations

import copy
import dataclasses
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, cast

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from aquakin.core.conditions import SpatialConditions
from aquakin.core.hints import did_you_mean
from aquakin.core.jacobian_pattern import jacobian_pattern
from aquakin.core.methanogens import has_methane_gas_phase, warn_not_growing_producers
from aquakin.core.model import CompiledModel
from aquakin.core.populations import warn_past_store_limits
from aquakin.core.time_expr import (
    UNLOCATED_ADVICE,
    compile_time_expression,
    has_unlocated_switch,
    is_time_expression,
)
from aquakin.integrate._common import (
    ExportableSolutionMixin,
    GradientCheckMixin,
    PlottableSolutionMixin,
    _HasNamedSpecies,
    _run_diffeqsolve,
    cached_jitted_solver,
    friendly_solve_errors,
    init_solver_settings,
    native_time_factor,
    reactor_settings_key,
    require_increasing_t_span,
    resolve_layered_atol,
    validate_t_eval,
)
from aquakin.integrate._config import (
    FixedWhenBuilt,
    ScaleCheckedConditions,
    SolverSettings,
    _clone_reactor,
    settings_snapshot,
)
from aquakin.integrate._moved import names_moved_settings
from aquakin.integrate._solution import report_steady_convergence
from aquakin.integrate._solver import (
    SampledCallable,
    check_solve_result,
    init_atol,
    solve_status,
    to_native_time,
    warn_if_dtmax_not_rescaled,
)
from aquakin.integrate.checks import CheckReport
from aquakin.integrate.colored_jacobian import (
    REACTOR_COLORED_MIN_STATES,
    REACTOR_COLORED_SENSITIVITY_MIN_STATES,
    StructuredJacobian,
    colored_implicit_solver,
    wants_colored_jacobian,
)
from aquakin.integrate.finite_volume import (
    Grid1D,
    diffusive_flux,
    divergence,
    green_gauss_gradient,
    limited_upwind_flux,
    robin_face_value,
    upwind_flux,
)
from aquakin.integrate.forward_sensitivity import (
    ForwardSensitivityMixin,
    SensitivityConfig,
    sensitivity_request,
)
from aquakin.integrate.mineral_check import check_profile
from aquakin.integrate.negative_check import check_saved_states
from aquakin.integrate.reactor_parameters import (
    ReactorParameter,
    ReactorParameters,
    parameter_model,
)
from aquakin.integrate.steady import solve_steady_state, steady_scale_floor
from aquakin.integrate.steady_check import check_reactor_state
from aquakin.utils.user_frames import USER_CALL_SKIP


@dataclass
class AxialFlowSolution(_HasNamedSpecies, PlottableSolutionMixin, ExportableSolutionMixin):
    """Solution returned by :class:`DispersedFlowReactor` and :class:`TanksInSeries`.

    Attributes
    ----------
    t : jnp.ndarray
        Times at which the solution was recorded, shape ``(n_t,)``, in the
        model's time unit, or in the ``time_unit`` the solve was given;
        ``[inf]`` for a steady state.
    C : jnp.ndarray
        **Outlet** concentration, shape ``(n_t, n_species)``: the last cell
        (the last tank), which is what a tracer test measures; from a reactor
        given by ``reactor.at(...)``, the concentration at that position.
        :meth:`C_named`, :meth:`to_dataframe` and :meth:`plot` read it. As for
        every reactor, this is the raw integrated state and may hold small
        transient negatives when the model clips negative states in its rates.
    profile : jnp.ndarray
        Concentration in every cell, shape ``(n_t, n_cells, n_species)``.
    x : jnp.ndarray
        Cell centres, shape ``(n_cells,)``: axial position for a
        :class:`DispersedFlowReactor`, fraction of the volume for a
        :class:`TanksInSeries`.
    model : CompiledModel
        The model that produced this solution.
    converged : bool, jnp.ndarray or None
        From ``steady_state``: ``True`` if the scaled residual fell to ``tol``
        within ``max_iter`` iterations. A ``False`` result is the last iterate,
        not a steady profile. ``None`` for a time integration.
    iterations : int, jnp.ndarray or None
        From ``steady_state``: the iteration count. ``None`` for a time
        integration.
    residual : float, jnp.ndarray or None
        From ``steady_state``: the final scaled residual
        ``max_i |f_i| / max(|y_i|, floor_i)``, the floor the starting profile's
        own scale. ``None`` for a time integration.
        Under an outer ``jit`` trace, ``converged``, ``iterations`` and
        ``residual`` are traced values, as for :meth:`aquakin.Plant.steady_state`.
    check : CheckReport or None
        From ``steady_state``: what a check of the profile, apart from the search,
        found (``print`` it). One that failed it is not ``converged``. ``None`` for a time
        integration, and where nothing was checked.
    """

    t: jnp.ndarray
    C: jnp.ndarray
    profile: jnp.ndarray
    x: jnp.ndarray
    model: CompiledModel
    converged: bool | jnp.ndarray | None = None
    iterations: int | jnp.ndarray | None = None
    residual: float | jnp.ndarray | None = None
    check: CheckReport | None = None

    def profile_named(self, species: str) -> jnp.ndarray:
        """Axial profile of one species over time.

        Parameters
        ----------
        species : str
            The species name.

        Returns
        -------
        jnp.ndarray
            Shape ``(n_t, n_cells)``.

        Raises
        ------
        KeyError
            If the species is unknown.
        """
        if species not in self.model.species_index:
            suffix = did_you_mean(species, self.model.species)
            raise KeyError(f"Unknown species '{species}'. Available: {self.model.species}.{suffix}")
        return self.profile[:, :, self.model.species_index[species]]


def parse_inlet(model: CompiledModel, inlet) -> tuple[jnp.ndarray, tuple]:
    """Split an inlet specification into constants and expressions of time.

    Parameters
    ----------
    model : CompiledModel
        The model whose species the inlet names.
    inlet : array-like or mapping
        A full ``(n_species,)`` vector, or ``{species: value}`` where each value
        is a number or an expression of time ``t``; species not named enter at
        zero.

    Returns
    -------
    constants : jnp.ndarray
        Shape ``(n_species,)``: the constant inlet values, zero where an
        expression takes over.
    expressions : tuple of (int, str)
        ``(species index, expression)`` for every species given as an
        expression of time.

    Raises
    ------
    ValueError
        If the vector has the wrong shape or the mapping names an unknown
        species.

    Warns
    -----
    UserWarning
        If an expression switches at a time a solve cannot find
        (:attr:`~aquakin.core.time_expr.ClockSwitches.unlocated`).
    aquakin.core.time_expr.TimeExpressionError
        If a value given as text reads as a non-finite number (``"nan"``).
    """
    n = model.n_species
    if not isinstance(inlet, Mapping):
        constants = jnp.asarray(inlet, dtype=float)
        if constants.shape != (n,):
            raise ValueError(
                f"inlet has shape {constants.shape}; give a ({n},) vector or a "
                "{species: value} mapping."
            )
        return constants, ()
    constants = jnp.zeros(n)
    expressions = []
    for name, value in inlet.items():
        if name not in model.species_index:
            suffix = did_you_mean(name, model.species)
            raise ValueError(f"inlet names unknown species '{name}'.{suffix}")
        index = model.species_index[name]
        if is_time_expression(value):
            expressions.append((index, value))
        elif isinstance(value, str):
            # Text that reads as a number is read as every time expression reads
            # it, so "nan" or "inf" is refused rather than run as the inlet.
            number = compile_time_expression(value, what=f"the inlet of '{name}'")(0.0)
            constants = constants.at[index].set(number)
        else:
            constants = constants.at[index].set(value)
    unlocated = [
        f"{model.species[index]}: {text!r}"
        for index, text in expressions
        if has_unlocated_switch(text, what=f"the inlet of '{model.species[index]}'")
    ]
    if unlocated:
        warnings.warn(
            f"The reactor's inlet: {UNLOCATED_ADVICE} Here: {'; '.join(unlocated)}.",
            UserWarning,
            skip_file_prefixes=USER_CALL_SKIP,
        )
    return constants, tuple(expressions)


class _Inlet:
    """``inlet(t, constants)``: the constants with each expression evaluated at ``t``.

    ``t`` is native time; an expression reads ``t * time_scale``, its clock in
    the unit of the solve's ``time_unit``. :attr:`switch_times` are where the
    expressions' ``step`` calls switch, on the same clock
    (:meth:`~aquakin.core.time_expr.TimeExpression.switch_times`): a solve
    ends a step on each (:meth:`landing_on_switches`), or once the reactor is
    quiet one step can span a whole delayed pulse and never see it.
    """

    def __init__(self, model: CompiledModel, expressions, time_scale: float = 1.0) -> None:
        self._compiled = tuple(
            (
                index,
                compile_time_expression(
                    text, time_scale=time_scale, what=f"the inlet of '{model.species[index]}'"
                ),
            )
            for index, text in expressions
        )
        # Concrete even when the inlet is built inside an outer trace (a fit's
        # jit): the times depend on the text alone, and a shared compiled solve
        # closes over them, so a tracer here would leak into the next trace.
        with jax.ensure_compile_time_eval():
            times = [fn.switch_times() for _, fn in self._compiled]
            self.switch_times = jnp.sort(jnp.concatenate(times)) if times else jnp.zeros((0,))
            rows = [fn.repeating_switches() for _, fn in self._compiled]
            self.repeats = jnp.concatenate(rows) if rows else jnp.zeros((0, 2))

    def __call__(self, t, constants):
        """The inlet vector at ``t``."""
        for index, fn in self._compiled:
            constants = constants.at[index].set(fn(t))
        return constants

    def landing_on_switches(self, rhs: Callable) -> Callable:
        """``rhs``, its steps crossing the jumps at :attr:`switch_times` and at every
        occurrence of :attr:`repeats`, when there are any."""
        if self.repeats.shape[0] == 0 and self.switch_times.shape[0] == 0:
            return rhs
        return SampledCallable(rhs, jnp.zeros((0,)), self.repeats, self.switch_times)


def _compile_inlet(model: CompiledModel, expressions, time_scale: float = 1.0) -> _Inlet:
    """The inlet of a solve (:class:`_Inlet`) from :func:`parse_inlet`'s expressions."""
    return _Inlet(model, expressions, time_scale)


def _require_nonnegative(value, what: str):
    """Raise unless a concrete ``value`` is finite and ``>= 0``; a traced one passes."""
    try:
        number = float(value)
    except jax.errors.ConcretizationTypeError:
        return
    if not (number >= 0 and number < float("inf")):
        raise ValueError(f"{what} must be finite and >= 0, got {number}.")


class _AxialFlowReactor(
    FixedWhenBuilt, GradientCheckMixin, ForwardSensitivityMixin, ScaleCheckedConditions
):
    """The method-of-lines solve both axial-flow reactors share.

    A subclass defines ``_face_fluxes()``, which gives the face-flux function
    ``fluxes(cells, inlet, dispersion)`` of its geometry and the settings it
    holds now (a compiled solve keyed on :meth:`_geometry_key` and the settings
    key can then be shared across instances), sets ``self._dispersion`` and
    ``self._kind``, then calls :meth:`_setup`. A subclass with a parameter
    of its own to fit offers a ``parameter_model`` property
    (:func:`~aquakin.integrate.reactor_parameters.parameter_model`) and
    ``_dispersion_from``.
    """

    _kind: str
    _fixed = ("grid",)
    # The unit ``t`` has in the reactor's own inlet expressions when a solve
    # names none; ``None`` is the model's (:meth:`with_inlet_clock`).
    _inlet_clock: str | None = None
    # Weights over the cells that give ``C`` (``reactor.at(...)``); ``None``
    # reads the outlet, the last cell.
    _probe: np.ndarray | None = None
    _face_fluxes: Callable[[], Callable]
    _dispersion: ArrayLike
    _geometry_key: Callable[[], tuple]
    # The dispersion coefficient from the reactor's own parameter entries; only
    # a reactor whose ``parameter_model`` adds entries defines it.
    _dispersion_from: Callable[[jnp.ndarray], jnp.ndarray]

    def _setup(self, model, conditions, grid: Grid1D, settings: SolverSettings, inlet=None) -> None:
        conditions.validate_required(model.conditions_required)
        self.grid = grid
        init_solver_settings(self, model, settings)
        self._default_inlet = None if inlet is None else parse_inlet(model, inlet)
        self._sens_jit_cache: dict = {}
        self.conditions = conditions
        layered = partial(resolve_layered_atol, model, n_compartments=grid.n_cells)
        init_atol(self, settings.atol, layered, state_scaled=False)
        if not np.all(np.asarray(self.atol) > 0):
            raise ValueError(
                "atol must be positive: it sets the solver's noise floor and the "
                "advection limiter's flat-gradient scale atol / dx."
            )

    def _checked_conditions(self, conditions):
        """``conditions``, refused also unless given once or for each cell."""
        n_locations = max(conditions.n_locations, 1)
        if n_locations not in (1, self.n_cells):
            raise ValueError(
                f"conditions must have 1 location or one per cell ({self.n_cells}), "
                f"got {n_locations}."
            )
        return super()._checked_conditions(conditions)

    @property
    def n_cells(self) -> int:
        """Number of cells (tanks)."""
        return self.grid.n_cells

    def _read(self, cells: jnp.ndarray) -> jnp.ndarray:
        """``C`` from values over the cells, axis 1 of ``cells``: the outlet, or
        the position this reactor was given by ``at``."""
        if self._probe is None:
            return cells[:, -1]
        return jnp.einsum("c,tc...->t...", jnp.asarray(self._probe), cells)

    def _probed(self, weights: np.ndarray):
        """A copy of this reactor that reads ``C`` with these cell weights."""
        view = copy.copy(self)
        view._probe = weights
        return view

    def _initial_profile(self, C0) -> jnp.ndarray:
        C0 = jnp.asarray(C0, dtype=float)
        shape = (self.n_cells, self.model.n_species)
        if C0.shape == shape[1:]:
            return jnp.broadcast_to(C0, shape)
        if C0.shape == shape:
            return C0
        raise ValueError(
            f"C0 has shape {C0.shape}; give one value per species {shape[1:]} or a profile {shape}."
        )

    def _inputs(self, params, conditions):
        """``(model params, dispersion, condition fields)`` for one call.

        ``params`` is the model's vector, or the longer vector of
        :attr:`parameter_model` whose last entries are the reactor's own
        parameters; those replace the reactor's values for this call.
        """
        params = self.model.default_parameters() if params is None else self._checked(params)
        params, dispersion = self._split_params(params)
        return params, dispersion, self._fields(conditions)

    def _checked(self, params) -> jnp.ndarray:
        """``params`` as an array of the model's length or ``parameter_model``'s."""
        params = jnp.asarray(params)
        n_model, n_full = self.model.n_params, parameter_model(self).n_params
        lengths = (n_model,) if n_full == n_model else (n_model, n_full)
        if params.shape not in [(n,) for n in lengths]:
            expected = " or ".join(f"({n},)" for n in lengths)
            raise ValueError(f"params has shape {params.shape}, expected {expected}")
        return params

    def _split_params(self, params) -> tuple[jnp.ndarray, ArrayLike]:
        """The model's parameters and the dispersion they set (the reactor's own
        when ``params`` has only the model's entries)."""
        n_model = self.model.n_params
        if params.shape[0] > n_model:
            return params[:n_model], self._dispersion_from(params[n_model:])
        return params, self._dispersion

    def _fields(self, conditions):
        """The condition fields of a call: its override, or the reactor's own."""
        active = self._active_conditions(conditions)
        if active.n_locations != self.conditions.n_locations:
            raise ValueError(
                f"conditions override must have n_locations={self.conditions.n_locations}, "
                f"got {active.n_locations}."
            )
        return active.fields

    def with_inlet_clock(self, time_unit: str):
        """A copy whose own inlet expressions read ``t`` in ``time_unit`` when a
        solve names no unit (:class:`~aquakin.integrate._config.InletClockReactor`)."""
        return _clone_reactor(self, _inlet_clock=time_unit)

    def _own_inlet_factor(self, inlet) -> float:
        """Native time per unit of the inlet's ``t`` in a call that names no unit:
        an inlet given to the call is on the model's clock, the reactor's own on
        the one it holds (:meth:`with_inlet_clock`)."""
        clock = None if inlet is not None else self._inlet_clock
        return native_time_factor(self.model.time_unit, clock)

    def _settings_read_at_solve(self) -> tuple:
        """The geometry, and the clock of the reactor's own inlet, that a program
        compiled from this reactor holds."""
        return (*self._geometry_key(), self._own_inlet_factor(None))

    def _inlet(self, inlet):
        """The inlet of a call, or the reactor's own when the call gives none."""
        if inlet is not None:
            return parse_inlet(self.model, inlet)
        if self._default_inlet is None:
            raise ValueError(
                f"{type(self).__name__} has no inlet: give inlet= to this call, or to "
                "the reactor when it is built."
            )
        return self._default_inlet

    def _make_rhs(self, fields, inlet: Callable, stoich=None) -> Callable:
        """``rhs(t, cells, (params, dispersion, inlet_constants))``: transport plus reaction.

        ``stoich`` is the stoichiometry hoisted from the parameters of a solve;
        ``None`` evaluates it from the ``params`` in ``args`` at every call, so a
        derivative with respect to them (the steady state's implicit-function
        gradient) reaches the parameter-dependent coefficients.
        """
        model = self.model
        fluxes = self._face_fluxes()
        widths = self.grid.widths
        n = self.n_cells
        location = jnp.arange(n) if self.conditions.n_locations == n > 1 else jnp.zeros(n, int)

        def reaction(c, p, loc):
            return model.dCdt(c, p, fields, loc, stoich=stoich)

        def rhs(t, cells, args):
            p, dispersion, constants = args
            transport = divergence(fluxes(cells, inlet(t, constants), dispersion), widths)
            return transport + jax.vmap(reaction, in_axes=(0, None, 0))(cells, p, location)

        return rhs

    def solve(
        self,
        C0,
        t_span: tuple[float, float],
        t_eval: jnp.ndarray | None = None,
        *,
        inlet=None,
        params: jnp.ndarray | None = None,
        conditions: SpatialConditions | None = None,
        time_unit: str | None = None,
    ) -> AxialFlowSolution:
        """Integrate the reactor over a time span.

        Parameters
        ----------
        C0 : array-like
            Initial concentration: one value per species, shape
            ``(n_species,)``, filling every cell, or a profile of shape
            ``(n_cells, n_species)``.
        t_span : tuple of float
            ``(t_start, t_end)``, in the model's time unit unless ``time_unit``
            is given.
        t_eval : jnp.ndarray, optional
            Times at which to record the solution; ``None`` records the end
            point only.
        inlet : array-like or mapping, optional
            Inlet concentration: a ``(n_species,)`` vector, or ``{species:
            value}`` where each value is a number or an expression of time
            ``t`` (``"step(t - 10)"``, ``"5*exp(-t/30)"``), read in the unit
            of ``t_span``; species not named enter at zero. Defaults to the
            reactor's own ``inlet``.
        params : jnp.ndarray, optional
            Rate constant vector, shape ``(n_params,)``, or the longer vector
            ``parameter_model`` names, whose last entries (the
            ``dispersion_number`` of a :class:`DispersedFlowReactor`) replace
            the reactor's for this call. Defaults to
            ``model.default_parameters()``.
        conditions : SpatialConditions, optional
            Override the reactor's conditions for this call, with the same
            number of locations.
        time_unit : str, optional
            The unit ``t_span``, ``t_eval`` and the inlet expressions' ``t``
            are in (``"s"``, ``"min"``, ``"h"``, ``"d"``), when it is not the
            model's own (``model.time_unit``). The rate constants are
            unchanged, and the returned ``t`` is in this unit. ``dtmax`` stays
            in the model's unit, and a ``UserWarning`` says so when both are
            set.

        Returns
        -------
        AxialFlowSolution

        Raises
        ------
        ValueError
            On a wrongly shaped ``C0``, ``inlet`` or ``params``, an unknown
            inlet species, no inlet here or on the reactor, an invalid time
            span, or a ``time_unit`` for a model that declares none.
        aquakin.core.time_expr.TimeExpressionError
            If an inlet expression cannot be read.
        """
        y0 = self._initial_profile(C0)
        params, dispersion, fields = self._inputs(params, conditions)
        constants, expressions = self._inlet(inlet)
        t_span, t_eval, factor = to_native_time(self.model.time_unit, time_unit, t_span, t_eval)
        warn_if_dtmax_not_rescaled(self.dtmax, self.model.time_unit, time_unit, factor)
        inlet_factor = factor if time_unit is not None else self._own_inlet_factor(inlet)
        inlet_fn = _compile_inlet(self.model, expressions, time_scale=1.0 / inlet_factor)
        t0, t1 = require_increasing_t_span(t_span)
        t_eval_arr = None if t_eval is None else jnp.asarray(t_eval)
        if t_eval_arr is not None:
            validate_t_eval(t_eval_arr, t0, t1)

        # An explicit solver has no Newton matrix to colour.
        implicit = self.solver is None or isinstance(self.solver, diffrax.AbstractImplicitSolver)
        colored = implicit and wants_colored_jacobian(
            self.integrator.colored_jacobian, y0.size, REACTOR_COLORED_MIN_STATES
        )
        settings = reactor_settings_key(self)
        cache_key = (
            None
            if settings is None
            else (
                self._kind,
                id(self.model),
                settings,
                self._geometry_key(),
                self.conditions.n_locations,
                expressions,
                inlet_factor,
                # The span and the t_eval values are call arguments, so a new
                # window reuses the program; only the t_eval length is compiled in.
                None if t_eval_arr is None else tuple(t_eval_arr.shape),
                colored,
            )
        )
        example = (params, dispersion, constants, fields) if colored else None
        jitted = cached_jitted_solver(
            cache_key,
            lambda: self._build_jitted_solve(inlet_fn, t_eval_arr is not None, example),
            self.model,
            self.adjoint,
        )
        what = f"{type(self).__name__} solve"
        with friendly_solve_errors(what=what):
            ts, ys, result = jitted(y0, params, dispersion, constants, fields, t0, t1, t_eval_arr)
            ts, ys = check_solve_result(result, (ts, ys), max_steps=self.max_steps, what=what)
        check_saved_states(self, what, y0, ys, self._place_name)
        args = (params, dispersion, constants)
        self._check_minerals(what, ts, ys, args, fields, inlet_fn, expressions, factor)
        sol = self._solution(ts / factor, ys)
        if time_unit is not None:
            sol._requested_time_unit = time_unit
        return sol

    @staticmethod
    def _place_name(k: int) -> str:
        """Cell ``k`` as a message names it."""
        return f"cell {k}"

    def _check_minerals(self, what, ts, profiles, args, fields, inlet_fn, *inlet_key) -> None:
        """Warn of a mineral absent from the ``profiles`` that would grow.
        ``inlet_key`` is what ``inlet_fn`` was compiled from."""

        def cached(build):  # called with concrete states only, so its settings are concrete
            settings, geometry = reactor_settings_key(self), self._geometry_key()
            key = ("absent_minerals", self._kind, id(self.model), settings, geometry)
            key += (self.conditions.n_locations, inlet_key)
            return cached_jitted_solver(key, build, self.model)

        make_rhs = settings_snapshot(self)._make_rhs

        def rhs(t, cells, args):
            return make_rhs(args[1], inlet_fn)(t, cells, args[0])

        check_profile(
            what,
            self.model,
            ts,
            profiles,
            (args, fields),
            rhs,
            [self._place_name(i) for i in range(self.n_cells)],
            cached,
        )

    def _solution(self, t, profile, **convergence) -> AxialFlowSolution:
        return AxialFlowSolution(
            t=t,
            C=self._read(profile),
            profile=profile,
            x=jnp.asarray(self.grid.centres),
            model=self.model,
            **convergence,
        )

    def solve_sensitivity(
        self,
        C0,
        t_span: tuple[float, float],
        t_eval: jnp.ndarray | None = None,
        *,
        params,
        sens_params,
        inlet=None,
        conditions: SpatialConditions | None = None,
        options: SensitivityConfig = SensitivityConfig(),
    ) -> tuple[AxialFlowSolution, jnp.ndarray]:
        """Solve and return the forward sensitivity ``dC/dtheta`` alongside ``C``.

        Integrates the state and its sensitivity over every cell as one
        augmented system with adaptive control over both, so the sensitivity
        is exact and finite without the ``dtmax`` cap that ordinary AD through
        a stiff solve needs (see :mod:`aquakin.integrate.forward_sensitivity`).

        Parameters
        ----------
        C0, t_span, t_eval, inlet, conditions
            As for :meth:`solve`.
        params : jnp.ndarray
            The model's parameter vector, or the longer vector
            :attr:`parameter_model` names; the reactor's own parameters it
            leaves out take their values as built.
        sens_params : list of str or int
            Names in :attr:`parameter_model` (``"dispersion_number"`` among
            them for a :class:`DispersedFlowReactor`), or indices into its
            vector, to differentiate with respect to.
        options : SensitivityConfig, optional
            Tolerances on ``S`` (CVODES defaults: the state's ``rtol`` and
            ``atol / |theta_k|``) and the linear-solve choice: ``shared_factor``
            ``None`` uses the simultaneous corrector for more than one
            sensitivity parameter.

        Returns
        -------
        sol : AxialFlowSolution
            The state over every cell, as :meth:`solve` returns it.
        S : jnp.ndarray
            ``dC/dtheta`` of ``sol.C`` (the outlet, or the position given by
            ``at``), shape ``(n_t, n_species, n_sens_params)``.

        Raises
        ------
        ValueError
            On the input errors of :meth:`solve`, or an empty ``sens_params``.
        KeyError
            If a name in ``sens_params`` is not a parameter.
        """
        view = parameter_model(self)
        full = self._checked(params)
        if full.shape[0] < view.n_params:
            full = jnp.concatenate([full, view.default_parameters()[full.shape[0] :]])
        request = sensitivity_request(view, sens_params, options)
        y0 = self._initial_profile(C0)
        fields = self._fields(conditions)
        constants, expressions = self._inlet(inlet)
        span = require_increasing_t_span(t_span)
        shape = y0.shape
        inlet_factor = self._own_inlet_factor(inlet)
        inlet_fn = _compile_inlet(self.model, expressions, time_scale=1.0 / inlet_factor)
        snapshot = settings_snapshot(self)
        make_rhs, split = snapshot._make_rhs, snapshot._split_params

        def make_f_flat(args):
            rhs = make_rhs(args[0], inlet_fn)

            def f_flat(t, y, p):
                model_params, dispersion = split(p)
                cells = rhs(t, y.reshape(shape), (model_params, dispersion, args[1]))
                return cells.reshape(-1)

            return inlet_fn.landing_on_switches(f_flat)

        if options.shared_factor is not False and wants_colored_jacobian(
            self.integrator.colored_jacobian, y0.size, REACTOR_COLORED_SENSITIVITY_MIN_STATES
        ):
            example = _shapes((span[0], y0.reshape(-1), full, (fields, constants)))

            def pattern():
                def flat(t, y, p, args):
                    return make_f_flat(args)(t, y, p)

                return jacobian_pattern(flat, *example, wrt=1).pattern

            request = dataclasses.replace(request, shared_factor=True, pattern=pattern)
        ts, ys, S = self._forward_sensitivity_solve(
            make_f_flat,
            y0,
            full,
            (fields, constants),
            request,
            span=span,
            t_eval=t_eval,
            rhs_key=(expressions, inlet_factor, self._geometry_key(), self.conditions.n_locations),
        )
        profile = ys.reshape(ys.shape[0], *shape)
        return self._solution(ts, profile), self._read(S.reshape(*profile.shape, -1))

    def _build_jitted_solve(self, inlet_fn, has_t_eval, example=None):
        """Build the compiled solve; geometry and inlet expressions are baked in.

        The span ``(t0, t1)`` and ``t_eval`` are arguments of the compiled solve,
        so a solve over a new window, or onto a new grid of the same length,
        reuses it.

        The solve runs on the flattened ``(n_cells * n_species,)`` state.
        ``example`` is ``(params, dispersion, constants, fields)`` of a call
        (only their shapes are read) to colour the implicit step's Jacobian from
        the traced pattern of the right-hand side; ``None`` keeps it dense.
        """
        make_rhs = settings_snapshot(self)._make_rhs
        model = self.model
        shape = (self.n_cells, model.n_species)
        atol = jnp.broadcast_to(jnp.asarray(self.atol), shape).reshape(-1)

        def flat_rhs(t, y, params, dispersion, constants, fields):
            rhs = make_rhs(fields, inlet_fn, stoich=model.compute_stoich(params))
            return rhs(t, y.reshape(shape), (params, dispersion, constants)).reshape(-1)

        solver = self.solver
        if example is not None:
            solver = colored_implicit_solver(
                flat_rhs,
                _shapes((0.0, atol, *example)),
                rtol=self.rtol,
                atol=atol,
                order=self.order,
                solver=self.solver,
            )
        kw: dict[str, Any] = dict(
            rtol=self.rtol,
            atol=atol,
            adjoint=self.adjoint,
            dtmax=self.dtmax,
            max_steps=self.max_steps,
            order=self.order,
            factormax=self.factormax,
            solver=solver,
        )

        @jax.jit
        def _solve(y0, params, dispersion, constants, fields, t0, t1, t_eval):
            saveat = diffrax.SaveAt(ts=t_eval) if has_t_eval else diffrax.SaveAt(t1=True)
            sol = _run_diffeqsolve(
                inlet_fn.landing_on_switches(lambda t, y, args: flat_rhs(t, y, *args)),
                t0=t0,
                t1=t1,
                y0=y0.reshape(-1),
                args=(params, dispersion, constants, fields),
                saveat=saveat,
                **kw,
            )
            return sol.ts, cast(jnp.ndarray, sol.ys).reshape(-1, *shape), solve_status(sol)

        return _solve

    def steady_state(
        self,
        inlet=None,
        *,
        params: jnp.ndarray | None = None,
        conditions: SpatialConditions | None = None,
        guess=None,
        tol: float = 1e-8,
        max_iter: int = 200,
        check: bool = True,
    ) -> AxialFlowSolution:
        """Solve for the steady profile under a constant inlet.

        The root of the right-hand side is found by pseudo-transient
        continuation (:func:`aquakin.integrate.steady.solve_steady_state`), and
        is differentiable with respect to ``params``, the dispersion, the
        inlet and the condition fields through the implicit function theorem.

        Nothing here checks that the profile found is the one the reactor reaches from
        ``guess``: one with an organism washed out can be found where a long
        :meth:`solve` keeps it (:meth:`aquakin.Plant.steady_state` checks for that).

        Parameters
        ----------
        inlet : array-like or mapping, optional
            As for :meth:`solve`, but every value must be a constant. Defaults
            to the reactor's own ``inlet``.
        params : jnp.ndarray, optional
            Rate constant vector, or the longer vector of :meth:`solve`.
            Defaults to ``model.default_parameters()``.
        conditions : SpatialConditions, optional
            Override the reactor's conditions for this call.
        guess : array-like, optional
            Starting profile, as ``C0`` of :meth:`solve`. Defaults to the inlet
            in every cell.
        tol : float, optional
            Convergence tolerance on the scaled residual
            ``max_i |f_i| / max(|y_i|, floor_i)``, the floor the starting
            profile's own scale (:func:`aquakin.integrate.steady.steady_scale_floor`),
            so the test stays relative for concentrations far below 1. It is a rate,
            per the model's time unit.
        max_iter : int, optional
            Iteration cap.
        check : bool, optional
            Check the profile found, apart from the search
            (:mod:`aquakin.integrate.steady_check`): that a small disturbance of it dies
            out, and that it would not still move by more than 1 %. What was found is in the result's
            ``check``; a profile that fails is not ``converged``. Nothing is checked under
            a ``jit``, ``grad`` or ``vmap`` trace, nor with ``False``. Default ``True``.

        Returns
        -------
        AxialFlowSolution
            With ``t = [inf]``, one profile, the iteration's ``converged``,
            ``iterations`` and ``residual``, and ``check``. A result with ``converged=False``
            is the last iterate, not a steady profile.

        Raises
        ------
        ValueError
            If an inlet value is an expression of time, or on the input
            errors of :meth:`solve`.

        Warns
        -----
        RuntimeWarning
            When the iteration stops without reaching ``tol``, with its
            iteration count and residual. Not under an outer ``jit`` trace,
            where ``converged`` is a traced value: read it from the result.
        CheckWarning
            When the profile failed its check.
        """
        params, dispersion, fields = self._inputs(params, conditions)
        constants, expressions = self._inlet(inlet)
        if expressions:
            names = [self.model.species[index] for index, _ in expressions]
            raise ValueError(
                f"steady_state needs a constant inlet; {names} are given as expressions of time."
            )
        y0 = self._initial_profile(constants if guess is None else guess)
        colored = wants_colored_jacobian(
            self.integrator.colored_jacobian, y0.size, REACTOR_COLORED_MIN_STATES
        )
        # The atol in the settings key sets the limiter's scale, baked into the fluxes.
        cache_key = (
            f"{self._kind}_steady",
            id(self.model),
            reactor_settings_key(self),
            self._geometry_key(),
            self.conditions.n_locations,
            float(tol),
            int(max_iter),
            colored,
        )
        example = (y0, (params, dispersion, constants), fields) if colored else None
        steady = cached_jitted_solver(
            cache_key, lambda: self._build_steady_solve(tol, max_iter, example), self.model
        )
        args = (params, dispersion, constants)
        state, converged, iterations, residual, *found = steady(y0, *args, fields)
        converged, iterations, residual = report_steady_convergence(
            converged,
            iterations,
            residual,
            solver=f"{type(self).__name__}.steady_state",
            tolerance=f"tol={tol:g}",
            remedy="raise max_iter or start from a guess= nearer the steady profile. If "
            "the residual stays put as max_iter grows (a species held at zero by the "
            "non-negativity bound), the discrete scheme has no non-negative steady "
            "profile there and a looser tol= would accept one that is not steady: "
            "integrate forward with solve() from this iterate instead, and report the "
            "case as a defect of the scheme.",
        )
        report = None
        if check:
            rhs = self._make_rhs(fields, lambda t, c: c)
            converged, report = check_reactor_state(
                f"{type(self).__name__}.steady_state",
                converged,
                state,
                y0.reshape(-1),
                lambda y: rhs(0.0, jnp.asarray(y).reshape(y0.shape), args).reshape(-1),
                tuple(found),
                self.model,
                [f"cell {i}" for i in range(self.n_cells)],
            )
        cells = state.reshape(y0.shape)
        what = f"{type(self).__name__} steady state"
        warn_past_store_limits(
            what, [(f"cell {i}", self.model, c, params) for i, c in enumerate(cells)]
        )
        if has_methane_gas_phase(self.model):
            per_cell = self.conditions.n_locations == self.n_cells > 1
            warn_not_growing_producers(
                what,
                [
                    (f"cell {i}", self.model, c, params, fields, i if per_cell else 0)
                    for i, c in enumerate(cells)
                ],
            )
        self._check_minerals(what, [jnp.inf], cells[None], args, fields, lambda t, c: c)
        return self._solution(
            jnp.asarray([jnp.inf]),
            state.reshape(y0.shape)[None],
            converged=converged,
            iterations=iterations,
            residual=residual,
            check=report,
        )

    def _build_steady_solve(self, tol, max_iter, example=None):
        """Build the compiled steady-state solve; the geometry is baked in.

        ``example`` is ``(y0, (params, dispersion, constants), fields)`` of a
        call (only their shapes are read) to colour the solve: each iteration's
        Jacobian is then formed from the colours of the right-hand side's traced
        pattern and the step solved block by block (a
        :class:`~aquakin.integrate.colored_jacobian.StructuredJacobian`), and so
        is the implicit-function-theorem gradient. ``None`` keeps them dense.
        """
        make_rhs = settings_snapshot(self)._make_rhs
        shape = (self.n_cells, self.model.n_species)

        def flat(y, args, fields):
            return make_rhs(fields, lambda t, c: c)(0.0, y.reshape(shape), args).reshape(-1)

        jac_fn = None
        if example is not None:
            y0, args, fields = example
            pattern = jacobian_pattern(flat, *_shapes((y0.reshape(-1), args, fields)), wrt=0)
            jac_fn = StructuredJacobian.from_pattern(pattern.pattern)

        @jax.jit
        def _steady(y0, params, dispersion, constants, fields):
            # The condition fields go in with the parameters, so the
            # implicit-function gradient reaches them as it does the transient's.
            def rhs_flat(y, args):
                *inputs, fields_ = args
                return flat(y, tuple(inputs), fields_)

            start = jax.lax.stop_gradient(y0).reshape(-1)
            result = solve_steady_state(
                rhs_flat,
                (params, dispersion, constants, fields),
                start,
                jac_fn=jac_fn,
                tol=tol,
                max_iter=max_iter,
                scale_floor=steady_scale_floor(start),
                nonneg=True,
            )
            numbers = result.state, result.converged, result.iterations, result.residual
            return *numbers, result.rate, result.jacobian

        return _steady


def _shapes(tree):
    """``tree`` with every array replaced by its ``jax.ShapeDtypeStruct``."""
    return jax.tree.map(lambda a: jax.ShapeDtypeStruct(jnp.shape(a), jnp.result_type(a)), tree)


def _dispersed_flow_fluxes(grid: Grid1D, velocity: float, epsilon) -> Callable:
    """Face fluxes of advection with axial dispersion, Danckwerts in, zero gradient out.

    ``epsilon`` is the limiter's flat-gradient scale per cell and species.
    """
    face_velocity = jnp.full(grid.n_cells + 1, velocity)
    # Half the first cell: the distance from the inlet face to the first centre.
    half = float(grid.face_spacing[0])

    def fluxes(cells, inlet, dispersion):
        # Danckwerts: the total flux through the inlet face is u * C_in, so the
        # face value c_b satisfies u C_in = u c_b - D (C_0 - c_b) / half.
        conductance = dispersion / half
        inlet_face = robin_face_value(cells[0], inlet, velocity, conductance)
        outlet_face = cells[-1]
        gradient = green_gauss_gradient(cells, grid, inlet_face, outlet_face)
        advective = limited_upwind_flux(
            cells, face_velocity, grid, inlet_face, outlet_face, gradient, epsilon, positive=True
        )
        nodes = jnp.concatenate([inlet_face[None, :], cells, outlet_face[None, :]], axis=0)
        diffusivity = jnp.broadcast_to(dispersion, (cells.shape[1],))
        return advective + diffusive_flux(nodes, diffusivity, grid.face_spacing)

    return fluxes


@dataclass(frozen=True)
class AxialGeometry:
    """The length of a :class:`DispersedFlowReactor` and its cells.

    Parameters
    ----------
    length : float
        Reactor length, positive.
    n_cells : int, optional
        Number of equal cells along it (default 50); use more to resolve
        sharp fronts at a high Péclet number.

    Raises
    ------
    ValueError
        If ``length`` is not positive or ``n_cells`` is not a positive integer.
    """

    length: float
    n_cells: int = 50

    def __post_init__(self):
        self.grid()  # checks both values

    def grid(self) -> Grid1D:
        """The ``n_cells`` equal cells over ``[0, length]``."""
        return Grid1D.uniform(self.length, self.n_cells)


class DispersedFlowReactor(_AxialFlowReactor):
    """One-dimensional advection--dispersion--reaction reactor.

    Solves ``dC/dt = -u dC/dx + D d2C/dx2 + R(C)`` over ``0 <= x <= length``
    with a constant velocity ``u`` and axial dispersion coefficient ``D``, the
    standard model of a non-ideal contactor, a packed or soil column, or a
    river reach. ``D -> 0`` recovers the :class:`PlugFlowReactor`; ``D -> inf``
    a single stirred tank.

    **Scheme.** Cell-centred finite volume on ``n_cells`` equal cells. The
    advective face value is reconstructed from the upwind cell with its
    Green--Gauss gradient, limited by the van Albada limiter
    (:func:`~aquakin.integrate.finite_volume.limited_upwind_flux`): second
    order in space where the profile is smooth, first order at extrema and
    steep fronts, without oscillation, and differentiable throughout. The
    limiter's constant ``eps`` is set per species to ``atol / dx``: a gradient
    below the solver's noise floor across one cell counts as flat. Without it
    the limiter is not differentiable on a flat profile, and the implicit
    solver's Newton iteration stalls there (from any uniform start). Each
    reconstruction is also bounded below its cell's value
    (:func:`~aquakin.integrate.finite_volume.positivity_bounded_increment`),
    so no cell carries out more than it holds and a species consumed along
    the line stays non-negative. The
    dispersive flux is the central difference ``D (C_i - C_(i+1)) / dx``
    (second order). The inlet is Danckwerts -- the total flux through it is
    ``u C_in`` -- and the outlet is zero-gradient. Time integration is the
    adaptive implicit solver every reactor uses.

    Parameters
    ----------
    model : CompiledModel
        Compiled reaction model. Every species disperses with the same ``D``.
    conditions : SpatialConditions
        One location (uniform), or one per cell.
    geometry : AxialGeometry
        The reactor's length and the number of equal cells it is divided into.
    velocity : float
        Mean (interstitial) velocity, in length per the model's time unit.
    dispersion : float, optional
        Axial dispersion coefficient ``D``, in length² per the model's time
        unit.
    dispersion_number : float, optional
        ``D / (u L)``, the reciprocal of the Péclet number. Give exactly one of
        ``dispersion`` and ``dispersion_number``. Either may be a traced value,
        so a gradient can be taken with respect to it. The dispersion number
        is also the last entry of :attr:`parameter_model`, under the name
        ``"dispersion_number"``, so :func:`aquakin.calibrate` can fit it.
    inlet : array-like or mapping, optional
        The inlet :meth:`solve` and :meth:`steady_state` use when a call gives
        none, in the form :meth:`solve` takes.
    settings : SolverSettings, optional
        Tolerances and solver configuration.

    Raises
    ------
    ValueError
        If both or neither of ``dispersion`` and ``dispersion_number`` are
        given, either is negative, the geometry is not positive, the
        conditions have neither one location nor one per cell, or ``inlet``
        names an unknown species.
    """

    _kind = "dispersed_flow"
    # The dispersion coefficient and number are worked out from the last two.
    _fixed = ("grid", "geometry", "length", "velocity")

    @names_moved_settings
    def __init__(
        self,
        model: CompiledModel,
        conditions: SpatialConditions,
        geometry: AxialGeometry,
        velocity: float,
        *,
        dispersion=None,
        dispersion_number=None,
        inlet=None,
        settings: SolverSettings = SolverSettings(),
    ) -> None:
        if (dispersion is None) == (dispersion_number is None):
            raise ValueError(
                "Give exactly one of dispersion= (the coefficient D) and "
                "dispersion_number= (D / (u L))."
            )
        if not velocity > 0:
            raise ValueError(f"velocity must be positive, got {velocity}.")
        grid = geometry.grid()
        self.geometry = geometry
        self.length = float(geometry.length)
        self.velocity = float(velocity)
        # Exactly one is given (checked above).
        if dispersion_number is not None:
            _require_nonnegative(dispersion_number, "dispersion_number")
            dispersion = dispersion_number * self.velocity * self.length
        else:
            assert dispersion is not None, "exactly one of the two is given"
            _require_nonnegative(dispersion, "dispersion")
        self._dispersion = dispersion
        self._setup(model, conditions, grid, settings, inlet)
        own = ReactorParameter("dispersion_number", self.dispersion_number)
        self._parameter_model = ReactorParameters(model, (own,))

    def _face_fluxes(self) -> Callable:
        """The face fluxes, their limiter's flat-gradient scale ``atol / dx``
        read from the ``atol`` the reactor holds now: a compiled solve is
        keyed on that ``atol``, so the scale it closes over is the key's."""
        epsilon = jnp.asarray(self.atol) / self.grid.widths[:, None]
        return _dispersed_flow_fluxes(self.grid, self.velocity, epsilon)

    @property
    def parameter_model(self) -> ReactorParameters:
        """The model's parameters, then ``"dispersion_number"``.

        The vector it names is what :meth:`solve` and :meth:`steady_state`
        take as ``params`` to set the dispersion number too, and what
        :func:`aquakin.calibrate`, :func:`aquakin.sensitivity`,
        :func:`aquakin.fisher_information` and
        :func:`aquakin.profile_likelihood` read for this reactor.
        """
        return self._parameter_model

    def _dispersion_from(self, own) -> jnp.ndarray:
        return own[0] * self.velocity * self.length

    def at(self, x: float) -> DispersedFlowReactor:
        """The same reactor, read at position ``x`` instead of the outlet.

        Its solutions' ``C`` is the concentration at ``x``, interpolated
        linearly between the cell centres (and equal to the last cell from the
        last centre to the outlet, which has zero gradient), so
        :func:`aquakin.calibrate`, :func:`aquakin.fisher_information`,
        :func:`aquakin.profile_likelihood` and :meth:`solve_sensitivity` read a
        probe there. Everything else, its compiled solves included, is shared
        with this reactor.

        Parameters
        ----------
        x : float
            Distance from the inlet, between the first cell centre and
            ``length``.

        Returns
        -------
        DispersedFlowReactor

        Raises
        ------
        ValueError
            If ``x`` is outside that range.
        """
        centres = np.asarray(self.grid.centres)
        if not centres[0] <= x <= self.length:
            raise ValueError(
                f"x must lie between the first cell centre ({centres[0]:g}) and the "
                f"length ({self.length:g}), got {x}; use more cells to read nearer "
                "the inlet."
            )
        eye = np.eye(self.n_cells)
        return self._probed(np.array([np.interp(x, centres, column) for column in eye]))

    @property
    def dispersion(self):
        """The axial dispersion coefficient ``D``."""
        return self._dispersion

    @property
    def dispersion_number(self):
        """``D / (u L)``, the reciprocal of the Péclet number."""
        return self._dispersion / (self.velocity * self.length)

    def _geometry_key(self) -> tuple:
        # The grid the fluxes close over, and not ``length``, which can be assigned.
        return (self.velocity, self.grid.edges.tobytes())


def _tanks_fluxes(n_tanks: int, velocity: float) -> Callable:
    """First-order upwind face fluxes with no dispersion: the tanks-in-series exchange."""
    face_velocity = jnp.full(n_tanks + 1, velocity)

    def fluxes(cells, inlet, dispersion):
        return upwind_flux(cells, face_velocity, inlet, cells[-1])

    return fluxes


class TanksInSeries(_AxialFlowReactor):
    """``N`` equal stirred tanks in series, in one state vector.

    Each tank of volume ``V/N`` takes the outflow of the one before it:
    ``dC_i/dt = (N / tau) (C_(i-1) - C_i) + R(C_i)``, with ``C_0`` the inlet
    and ``tau`` the residence time of the whole train. It is the finite-volume
    core with first-order upwind advection and no dispersion on ``N`` equal
    cells, which is exactly this system. ``N = 1`` is a single CSTR; ``N ->
    inf`` approaches plug flow.

    Parameters
    ----------
    model : CompiledModel
        Compiled reaction model.
    conditions : SpatialConditions
        One location (uniform), or one per tank.
    n_tanks : int
        Number of tanks, at least 1.
    residence_time : float
        Hydraulic residence time of the whole train, ``V / Q``, in the
        model's time unit.
    inlet : array-like or mapping, optional
        The inlet :meth:`solve` and :meth:`steady_state` use when a call gives
        none, in the form :meth:`solve` takes.
    settings : SolverSettings, optional
        Tolerances and solver configuration.

    Raises
    ------
    ValueError
        If ``n_tanks`` is not a positive integer, ``residence_time`` is not
        positive, or ``inlet`` names an unknown species.
    """

    _kind = "tanks_in_series"
    _dispersion = 0.0

    @names_moved_settings
    def __init__(
        self,
        model: CompiledModel,
        conditions: SpatialConditions,
        n_tanks: int,
        residence_time: float,
        *,
        inlet=None,
        settings: SolverSettings = SolverSettings(),
    ) -> None:
        if isinstance(n_tanks, bool) or int(n_tanks) != n_tanks or n_tanks < 1:
            raise ValueError(f"n_tanks must be a positive integer, got {n_tanks}.")
        if not residence_time > 0:
            raise ValueError(f"residence_time must be positive, got {residence_time}.")
        self.residence_time = float(residence_time)
        # Unit length, so a cell's width is its tank's share of the volume.
        grid = Grid1D.uniform(1.0, int(n_tanks))
        self._setup(model, conditions, grid, settings, inlet)

    def _face_fluxes(self) -> Callable:
        """The first-order upwind exchange between the tanks, which no setting
        enters."""
        return _tanks_fluxes(self.n_cells, 1.0 / self.residence_time)

    @property
    def n_tanks(self) -> int:
        """Number of tanks."""
        return self.n_cells

    def at(self, tank: int) -> TanksInSeries:
        """The same train, read at the outlet of tank ``tank`` instead of the last.

        Its solutions' ``C`` is that tank's concentration, so
        :func:`aquakin.calibrate`, :func:`aquakin.fisher_information`,
        :func:`aquakin.profile_likelihood` and :meth:`solve_sensitivity` read a
        sample taken there. Everything else, its compiled solves included, is
        shared with this train.

        Parameters
        ----------
        tank : int
            The tank, from 1 (the first) to ``n_tanks`` (the outlet).

        Returns
        -------
        TanksInSeries

        Raises
        ------
        ValueError
            If ``tank`` is not an integer from 1 to ``n_tanks``.
        """
        if isinstance(tank, bool) or int(tank) != tank or not 1 <= tank <= self.n_tanks:
            raise ValueError(f"tank must be an integer from 1 to {self.n_tanks}, got {tank}.")
        return self._probed(np.eye(self.n_tanks)[int(tank) - 1])

    def _geometry_key(self) -> tuple:
        return (self.residence_time, self.n_cells)
