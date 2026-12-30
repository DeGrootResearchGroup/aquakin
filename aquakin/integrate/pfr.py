"""Plug-flow reactor (1-D, steady-state) integrator."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import diffrax
import jax
import jax.numpy as jnp

from aquakin.core.charts import Axis
from aquakin.core.conditions import SpatialConditions
from aquakin.core.model import CompiledModel
from aquakin.integrate._common import (
    ExportableSolutionMixin,
    GradientCheckMixin,
    PlottableSolutionMixin,
    _HasNamedSpecies,
    cached_jitted_solver,
    friendly_solve_errors,
    init_solver_settings,
    reactor_settings_key,
    resolve_state_atol,
    solve_chemistry,
    validate_C0_params,
)
from aquakin.integrate._config import ScaleCheckedConditions, SolverSettings
from aquakin.integrate._moved import names_moved_settings
from aquakin.integrate._solver import (
    SampledCallable,
    check_solve_result,
    init_atol,
    interpolated_conditions,
    solve_status,
    state_scaled_atol,
)
from aquakin.integrate.forward_sensitivity import (
    ForwardSensitivityMixin,
    SensitivityConfig,
    prepare_sensitivity,
    sensitivity_request,
)
from aquakin.integrate.mineral_check import check_local
from aquakin.integrate.negative_check import check_saved_states


@dataclass
class PFRSolution(_HasNamedSpecies, PlottableSolutionMixin, ExportableSolutionMixin):
    """
    Solution returned by :meth:`PlugFlowReactor.solve`.

    Attributes
    ----------
    x : jnp.ndarray
        Axial positions at which the solution was recorded, shape ``(n_points,)``.
    C : jnp.ndarray
        Concentration profile, shape ``(n_points, n_species)``. This is the raw
        integrated state. If the model sets ``clip_negative_states``, individual
        entries may be **small transient negatives**: the ``max(C, 0)`` clamp is
        applied only when evaluating the reaction rates (and state-derived
        conditions), not to the saved state. These are a normal numerical
        transient, not an error; clip with ``jnp.maximum(sol.C, 0.0)`` for display
        if needed.
    model : CompiledModel
        Model used to produce this solution.
    """

    x: jnp.ndarray
    C: jnp.ndarray
    model: CompiledModel

    def _table_index(self):
        # A PFR profile is indexed by axial position, not time.
        return "x", self.x

    def _independent_axis(self) -> tuple[str, Axis]:
        return "xy", Axis("axial position", "m", "x")


class PlugFlowReactor(GradientCheckMixin, ForwardSensitivityMixin, ScaleCheckedConditions):
    """
    Steady-state plug-flow reactor.

    The chemistry RHS is integrated along the reactor axis:

    .. math:: \\frac{dC}{dx} = \\frac{1}{v}\\, \\mathbf{S}^T\\, r(C, p, \\theta(x))

    Condition fields supplied at ``n_locations`` grid points are linearly
    interpolated to the integrator's current ``x``.

    Parameters
    ----------
    model : CompiledModel
    conditions : SpatialConditions
        Either a uniform single-location conditions object, or a spatially
        resolved one with ``n_locations >= 2``. Grid points are assumed evenly
        spaced over ``[0, length]``.
    n_points : int
        Number of axial output points at which to record the solution.
    length : float
        Reactor length.
    velocity : float
        Bulk velocity through the reactor.
    settings : SolverSettings, optional
        Tolerances and solver configuration (``rtol``, ``atol``, ``integrator``,
        ``diff``); see :class:`BatchReactor` for each field. ``atol`` is a
        scalar or shape ``(n_species,)``; ``None`` (default) uses a
        per-component noise floor scaled off the model reference
        concentrations. Set ``integrator=IntegratorConfig(dtmax=...)`` for
        reverse-mode differentiation of a stiff model.
    """

    @names_moved_settings
    def __init__(
        self,
        model: CompiledModel,
        conditions: SpatialConditions,
        n_points: int,
        length: float,
        velocity: float,
        *,
        settings: SolverSettings = SolverSettings(),
    ) -> None:
        conditions.validate_required(model.conditions_required)
        if n_points < 2:
            raise ValueError(f"n_points must be >= 2, got {n_points}")
        if length <= 0:
            raise ValueError(f"length must be positive, got {length}")
        if velocity <= 0:
            raise ValueError(f"velocity must be positive, got {velocity}")
        init_solver_settings(self, model, settings)
        self.conditions = conditions
        self.n_points = int(n_points)
        self.length = float(length)
        self.velocity = float(velocity)
        # A default floor is lowered for an inlet below the model's reference scale.
        init_atol(self, settings.atol, partial(resolve_state_atol, model), state_scaled=True)

        self._sens_jit_cache: dict = {}

    @property
    def n_locations(self) -> int:
        """Number of points the reactor's own conditions are given at."""
        return max(self.conditions.n_locations, 1)

    @property
    def _x_grid(self) -> jnp.ndarray:
        """The positions of the condition points, evenly spaced over ``length``."""
        if self.n_locations == 1:
            return jnp.asarray([0.0])
        return jnp.linspace(0.0, self.length, self.n_locations)

    def solve(
        self,
        C0: jnp.ndarray,
        *,
        params: jnp.ndarray | None = None,
        conditions: SpatialConditions | None = None,
    ) -> PFRSolution:
        """
        Integrate the steady-state PFR.

        Parameters
        ----------
        C0 : jnp.ndarray
            Inlet concentration vector, shape ``(n_species,)``.
        params : jnp.ndarray, optional
            Rate constant vector, shape ``(n_params,)``. Defaults to
            ``model.default_parameters()``.
        conditions : SpatialConditions, optional
            Override the conditions stored on the reactor for this call. Must
            have the same number of locations as those.

        Returns
        -------
        PFRSolution
        """
        C0 = jnp.asarray(C0)
        params = self.model.default_parameters() if params is None else jnp.asarray(params)
        validate_C0_params(self.model, C0, params)

        active_conditions = self._active_conditions(conditions)
        if active_conditions.n_locations != self.conditions.n_locations:
            raise ValueError(
                f"conditions override must have n_locations="
                f"{self.conditions.n_locations}, got {active_conditions.n_locations}."
            )

        fields = active_conditions.fields

        # Shared across reactor instances: a reactor with the same model,
        # solver settings and geometry (velocity / length / grid) reuses one
        # compiled solver (see cached_jitted_solver). The geometry, the condition
        # grid and whether the conditions are a profile are baked into the
        # closure, so the key carries them; the condition *values* are a
        # runtime argument. A traced call bypasses the cache (settings is None).
        settings = reactor_settings_key(self)
        cache_key = (
            None
            if settings is None
            else (
                "pfr",
                id(self.model),
                settings,
                self.velocity,
                self.length,
                self.n_points,
                self.n_locations,
                self.atol_reference_scale,
            )
        )
        jitted = cached_jitted_solver(cache_key, self._build_jitted_solve, self.model, self.adjoint)
        with friendly_solve_errors(what="plug-flow reactor solve"):
            ts, ys, result = jitted(C0, params, fields)
            ts, ys = check_solve_result(
                result, (ts, ys), max_steps=self.max_steps, what="plug-flow reactor solve"
            )
        check_saved_states(self, "plug-flow reactor solve", C0, ys)
        check_local(
            "plug-flow reactor solve", self.model, ts, ys, params, self._x_grid, fields, axis="x"
        )
        return PFRSolution(x=ts, C=ys, model=self.model)

    def solve_sensitivity(
        self,
        C0: jnp.ndarray,
        *,
        params: jnp.ndarray,
        sens_params,
        conditions: SpatialConditions | None = None,
        options: SensitivityConfig = SensitivityConfig(),
    ) -> tuple[PFRSolution, jnp.ndarray]:
        """Solve and return the forward sensitivity ``dC/dtheta`` along the axis.

        Integrates the augmented ``[C; S]`` system over the reactor length with
        adaptive control over both, so the sensitivity profile is exact and
        finite without a ``dtmax`` cap (see
        :mod:`aquakin.integrate.forward_sensitivity`).

        Parameters
        ----------
        C0, conditions
            As for :meth:`solve`.
        params : jnp.ndarray
            Full parameter vector; keyword-only, matching :meth:`solve`.
        sens_params : list of str or int
            Namespaced parameter names (or integer indices into ``params``).
        options : SensitivityConfig, optional
            Tolerances on ``S`` (CVODES defaults: the state's ``rtol`` and
            ``atol / |theta_k|``) and the linear-solve choice: ``shared_factor``
            ``None`` uses the simultaneous corrector for more than one
            sensitivity parameter.

        Returns
        -------
        sol : PFRSolution
            The usual axial concentration profile.
        S : jnp.ndarray
            Sensitivity ``dC/dtheta`` at the axial output points, shape
            ``(n_points, n_species, n_sens_params)``.
        """
        C0, params = prepare_sensitivity(self.model, C0, params)
        request = sensitivity_request(self.model, sens_params, options)
        active = self._active_conditions(conditions)
        if active.n_locations != self.conditions.n_locations:
            raise ValueError(
                f"conditions override must have n_locations="
                f"{self.conditions.n_locations}, got {active.n_locations}."
            )
        fields = active.fields
        model = self.model
        velocity = self.velocity
        x_grid = self._x_grid
        single_loc = self.conditions.n_locations <= 1
        x_eval = jnp.linspace(0.0, self.length, self.n_points)

        def make_f_flat(cond_arrays):
            if single_loc:
                return lambda x, C, p: model.dCdt(C, p, cond_arrays, 0) / velocity
            # Steps land on the condition grid's nodes, as in ``solve``.
            cond_fn = interpolated_conditions(x_grid, cond_arrays)
            return SampledCallable(
                lambda x, C, p: model.dCdt(C, p, cond_fn(x), 0) / velocity, x_grid
            )

        # The augmented [y; S] solve resolves the sensitivity transient and is
        # step-hungrier than the primal; it honours the reactor's own max_steps
        # (the shared convention -- raise it on the reactor if the budget is hit).
        xs, y_traj, S_traj = self._forward_sensitivity_solve(
            make_f_flat,
            C0,
            params,
            fields,
            request,
            span=(0.0, self.length),
            t_eval=x_eval,
            rhs_key=(self.velocity, self.length, self.n_locations),
        )
        return PFRSolution(x=xs, C=y_traj, model=model), S_traj

    def _build_jitted_solve(self):
        """Build a jit-compiled inner PFR solver. Single signature suffices."""
        model = self.model
        velocity = self.velocity
        x_grid = self._x_grid
        single_loc = self.conditions.n_locations <= 1
        length = self.length
        rtol = self.rtol
        atol, reference_scale = self.atol, self.atol_reference_scale
        adjoint = self.adjoint
        dtmax = self.dtmax
        max_steps = self.max_steps
        order = self.order
        factormax = self.factormax
        solver = self.solver
        x_eval = jnp.linspace(0.0, length, self.n_points)

        @jax.jit
        def _solve(C0, params, fields):
            # Conditions at axial position x: a fixed dict for a single-location
            # reactor, else interpolated over the axial condition grid.
            # Every step lands on a node of the condition grid, so a feature
            # one node wide (a lamp bank, a dosing zone) cannot be stepped over.
            cond_fn = (lambda x: fields) if single_loc else interpolated_conditions(x_grid, fields)
            sol = solve_chemistry(
                model,
                C0,
                params,
                cond_fn=cond_fn,
                # Steady-state PFR: integrate over axial position, dC/dx =
                # (1/velocity) * dCdt.
                rate_scale=1.0 / velocity,
                saveat=diffrax.SaveAt(ts=x_eval),
                t0=0.0,
                t1=length,
                rtol=rtol,
                atol=state_scaled_atol(atol, C0, reference_scale),
                adjoint=adjoint,
                dtmax=dtmax,
                max_steps=max_steps,
                order=order,
                factormax=factormax,
                solver=solver,
            )
            return sol.ts, sol.ys, solve_status(sol)

        return _solve
