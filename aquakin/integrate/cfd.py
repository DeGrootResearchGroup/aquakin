"""CFD-coupled batch chemistry reactor.

:class:`CFDReactor` is the Python entry point for runtime coupling with a
CFD solver (e.g. OpenFOAM Option C in CLAUDE.md). It vectorises the
single-cell stiff-chemistry sub-problem over every CFD cell using
``jax.vmap``, then returns post-reaction concentrations as a NumPy array.

The intended usage from a C++ ``fvOptions``-style plugin is::

    reactor = aquakin.CFDReactor(model)
    # ... per timestep ...
    C_new = reactor.step(
        C,            # (n_cells, n_species)   float64 NumPy
        conditions,   # {name: (n_cells,)}     float64 NumPy
        dt,           # scalar float (seconds)
        params,       # (n_params,) NumPy or None
    )

The NumPy boundary keeps the pybind11 binding straightforward — the C++
side hands over contiguous ``double[]`` buffers and receives the same.

Columns of ``C`` follow ``model.species`` order; the C++ side is
responsible for assembling that array from its OpenFOAM volScalarFields in
the right order. The reactor's own
:attr:`CFDReactor.species_field_order` attribute exposes this contract.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial

import diffrax
import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.conditions import refuse_conditions_on_other_scale
from aquakin.core.model import CompiledModel
from aquakin.integrate._common import (
    friendly_solve_errors,
    init_solver_settings,
    reactor_settings_key,
    resolve_state_atol,
    solve_chemistry,
)
from aquakin.integrate._config import SolverAttributes, SolverSettings
from aquakin.integrate._moved import names_moved_settings
from aquakin.integrate._solver import (
    check_solve_result,
    init_atol,
    saved_steps,
    solve_status,
    state_scaled_atol,
)
from aquakin.integrate.negative_check import check_saved_states
from aquakin.integrate.trace_release import program_added


class CFDReactor(SolverAttributes):
    """
    Vectorised batch reactor for CFD operator-splitting.

    Each call to :meth:`step` advances the chemistry from the supplied
    cell-state for a transport sub-step ``dt``. Inside, every cell runs an
    independent stiff Diffrax integration via ``jax.vmap``.

    Parameters
    ----------
    model : CompiledModel
        Compiled reaction model.
    settings : SolverSettings, optional
        Tolerances and solver configuration of the per-cell solve (``rtol``,
        ``atol``, ``integrator``, ``diff``); see :class:`BatchReactor` for each
        field. ``atol`` is a scalar or shape ``(n_species,)``; ``None``
        (default) uses a per-component noise floor scaled off the model
        reference concentrations. ``diff`` is inert for :meth:`step`, the only
        public method: it returns NumPy (it converts at the pybind11 boundary
        and runs a host-side finiteness check), so gradients do not flow
        through it. ``diff`` applies only to advanced use of the internal
        jitted per-cell step in a differentiable context.
    on_nan : {"raise", "ignore"}, optional
        Policy when any cell produces a non-finite concentration (NaN or
        Inf) after the chemistry step.

        - ``"raise"`` (default) raises ``RuntimeError`` with the offending
          cell indices; the C++ caller is then expected to retry with a
          smaller transport timestep or otherwise recover.
        - ``"ignore"`` returns the array as-is, non-finite cells included,
          with **no signal** to the caller. This is the fast path (no
          per-step finiteness scan), but a non-finite cell crossing the
          pybind11 boundary is then undetectable unless the caller checks.
          When using ``"ignore"`` you should pass ``return_mask=True`` to
          :meth:`step` (or check finiteness yourself) so corrupted cells
          can be detected and recovered.

        Under ``"ignore"``, a cell is held back and reported only when its
        state or its rates are non-finite on entry to the step. A cell that
        starts finite but whose rates turn non-finite partway through its
        solve (for example a rate that reads the square root of a
        concentration difference that changes sign) is not caught: its solve
        rejects every step until it spends its step budget, and the whole
        step fails for every cell with the step-budget ``RuntimeError``
        (:class:`~aquakin.integrate.StepBudgetError`) that :meth:`step`
        documents. The failed
        solve's state is finite, so the cell cannot be told apart from a
        stiff one. Catch the error and retry with a smaller transport
        timestep, as under ``"raise"``.

    Attributes
    ----------
    model : CompiledModel
    species_field_order : list[str]
        Convenience: the order in which species columns of ``C`` must be
        supplied. Equal to ``model.species``.
    """

    @names_moved_settings
    def __init__(
        self,
        model: CompiledModel,
        *,
        settings: SolverSettings = SolverSettings(),
        on_nan: str = "raise",
    ) -> None:
        if on_nan not in ("raise", "ignore"):
            raise ValueError(f"on_nan must be 'raise' or 'ignore', got {on_nan!r}")
        init_solver_settings(self, model, settings)
        init_atol(self, settings.atol, partial(resolve_state_atol, model), state_scaled=True)
        self.on_nan = on_nan
        # Cache jit-compiled vmapped step keyed on n_cells and the solver settings.
        self._jit_cache: dict[tuple, Callable] = {}

        def entry_finite(C_cell, cond_cell, params):
            cond_arrays = {name: v[None] for name, v in cond_cell.items()}
            rate = model.dCdt(C_cell, params, cond_arrays, 0)
            return jnp.all(jnp.isfinite(C_cell)) & jnp.all(jnp.isfinite(rate))

        self._entry_finite = jax.jit(jax.vmap(entry_finite, in_axes=(0, 0, None)))

    @property
    def species_field_order(self) -> list[str]:
        """Order in which species columns of ``C`` must be supplied."""
        return list(self.model.species)

    @property
    def condition_field_names(self) -> list[str]:
        """Names of condition fields expected in ``conditions`` dict."""
        return list(self.model.conditions_required)

    def step(
        self,
        C: np.ndarray,
        conditions: Mapping[str, np.ndarray],
        dt: float,
        params: np.ndarray | None = None,
        *,
        return_mask: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """
        Advance chemistry by ``dt`` for every cell.

        Parameters
        ----------
        C : np.ndarray
            Cell concentrations, shape ``(n_cells, n_species)``. Columns
            follow ``self.species_field_order``.
        conditions : mapping str -> np.ndarray
            Per-cell condition arrays, each shape ``(n_cells,)``. Must
            include every name in ``self.condition_field_names``.
        dt : float
            Transport sub-step length over which to integrate chemistry.
            Must be positive.
        params : np.ndarray, optional
            Flat parameter vector, shape ``(n_params,)``. Defaults to
            ``model.default_parameters()``.
        return_mask : bool, optional
            If ``True``, also return a per-cell boolean mask of finite
            results, so the caller can detect non-finite cells even under
            ``on_nan="ignore"`` (where ``step`` otherwise gives no signal).
            Under ``on_nan="ignore"`` a cell that is non-finite on entry, or
            whose rates are (a NaN condition the rates read), comes back NaN
            and ``False`` here; it does not fail the step for the other cells.
            A cell whose rates turn non-finite only partway through its solve
            is not covered: the step raises the step-budget ``RuntimeError``
            instead (see ``on_nan`` in the class docstring).
            Default ``False`` keeps the plain-array return.

        Returns
        -------
        np.ndarray or tuple[np.ndarray, np.ndarray]
            Post-reaction concentrations, same shape as input ``C``. If
            ``return_mask=True``, a ``(C_new, finite_mask)`` tuple where
            ``finite_mask`` has shape ``(n_cells,)`` and is ``True`` for
            cells whose every species value is finite.

        Raises
        ------
        ValueError
            If ``C``, ``conditions``, ``dt`` or ``params`` has the wrong shape
            or value.
        RuntimeError
            If the per-cell solve exhausts its ``max_steps`` budget, whether
            or not this call compiled the step (a
            :class:`~aquakin.integrate.StepBudgetError`, whose message names
            the step budget and the remedies); or, under ``on_nan="raise"``, if any cell's result is
            non-finite. The C++ caller can catch it and retry with a smaller
            transport timestep.
        """
        C_np = np.ascontiguousarray(np.asarray(C, dtype=np.float64))
        if C_np.ndim != 2:
            raise ValueError(f"C must be 2-D (n_cells, n_species); got shape {C_np.shape}")
        n_cells, n_species_in = C_np.shape
        if n_species_in != self.model.n_species:
            raise ValueError(
                f"C has {n_species_in} species columns but model has "
                f"{self.model.n_species} species ({self.model.species})."
            )
        if n_cells < 1:
            raise ValueError(f"C must have at least 1 row; got {n_cells}")

        missing = set(self.model.conditions_required) - set(conditions)
        if missing:
            raise ValueError(
                f"conditions is missing required field(s): {sorted(missing)}. "
                f"Provided: {sorted(conditions)}"
            )
        cond_np: dict[str, np.ndarray] = {}
        for name in self.model.conditions_required:
            arr = np.asarray(conditions[name], dtype=np.float64)
            if arr.shape != (n_cells,):
                raise ValueError(
                    f"conditions[{name!r}] has shape {arr.shape}, expected ({n_cells},)."
                )
            cond_np[name] = arr
        # A non-finite cell is on no scale: ``on_nan`` decides what becomes of it.
        refuse_conditions_on_other_scale(
            self.model.condition_units,
            {name: arr[np.isfinite(arr)] for name, arr in cond_np.items()},
            "CFDReactor.step",
        )
        cond_jax = {name: jnp.asarray(arr) for name, arr in cond_np.items()}

        dt_f = float(dt)
        if not (dt_f > 0):
            raise ValueError(f"dt must be positive; got {dt_f}")

        if params is None:
            params_jax = self.model.default_parameters()
        else:
            params_np = np.asarray(params, dtype=np.float64)
            if params_np.shape != (self.model.n_params,):
                raise ValueError(
                    f"params has shape {params_np.shape}, expected ({self.model.n_params},)."
                )
            params_jax = jnp.asarray(params_np)

        # The step compiles in the solver settings (``rtol``, ``dtmax``, ...),
        # which can be set after construction, so they are keyed with the cell
        # count; ``atol`` is a runtime argument and is never traced here.
        cache_key = (n_cells, reactor_settings_key(self))
        inner = self._jit_cache.get(cache_key)
        if inner is None:
            program_added()
            inner = self._build_step()
            self._jit_cache[cache_key] = inner

        solvable = self._solvable_cells(C_np, cond_jax, params_jax)
        if solvable is not None and not solvable.any():
            C_new_np = np.full_like(C_np, np.nan)
            return (C_new_np, np.zeros(n_cells, dtype=bool)) if return_mask else C_new_np
        C_in, cond_in = jnp.asarray(C_np), cond_jax
        if solvable is not None:
            # A held cell takes the first solvable cell's state and conditions,
            # which its solve is known to start from, and is returned as NaN.
            donor = int(np.argmax(solvable))
            keep = jnp.asarray(solvable)
            C_in = jnp.where(keep[:, None], C_in, C_in[donor])
            cond_in = {k: jnp.where(keep, v, v[donor]) for k, v in cond_jax.items()}
        # The default atol follows the scale of the whole field, so a field far
        # below the model's reference concentrations is still solved to rtol.
        atol = state_scaled_atol(self.atol, C_in, self.atol_reference_scale)
        with friendly_solve_errors(what="CFD reactor step"):
            C_new, result = inner(C_in, cond_in, jnp.asarray(dt_f), params_jax, atol)
            if solvable is not None:
                C_new = jnp.where(keep[:, None], C_new, jnp.nan)
            C_new = check_solve_result(
                result, C_new, max_steps=self.max_steps, what="CFD reactor step"
            )
            C_new_np = np.asarray(C_new)
        # No cell is named: it would change from step to step, and Python repeats a
        # warning whose text differs.
        check_saved_states(self, "CFD reactor step", C_in, C_new_np[None])

        # The finiteness scan is only needed to raise or to build the mask;
        # under on_nan="ignore" without return_mask we skip it (fast path).
        if self.on_nan == "raise" or return_mask:
            finite_mask = np.all(np.isfinite(C_new_np), axis=1)
            if self.on_nan == "raise":
                bad_rows = np.where(~finite_mask)[0]
                if bad_rows.size:
                    raise RuntimeError(
                        f"CFDReactor.step produced non-finite concentrations in "
                        f"{bad_rows.size} cell(s); offending indices (first 10): "
                        f"{bad_rows[:10].tolist()}. Consider reducing dt."
                    )
            if return_mask:
                return C_new_np, finite_mask
        return C_new_np

    def _solvable_cells(self, C_np, cond_jax, params_jax):
        """Under ``on_nan="ignore"``, which cells can start a solve.

        A cell whose entry state or entry rate of change is non-finite (a NaN
        concentration, or a NaN condition the rates read) has every step
        rejected, so its solve would spend the whole step budget and fail the
        step for every cell. Such a cell is reported, not solved.

        Returns
        -------
        np.ndarray or None
            Shape ``(n_cells,)``, ``True`` for a solvable cell; ``None`` when
            every cell is (or ``on_nan="raise"``, which holds none back).
        """
        if self.on_nan != "ignore":
            return None
        solvable = np.asarray(self._entry_finite(jnp.asarray(C_np), cond_jax, params_jax))
        return None if solvable.all() else solvable

    def _build_step(self):
        """Construct the jit-compiled vmapped per-cell step,
        ``(C, conditions, dt, params, atol=None)``; ``atol=None`` uses the
        reactor's resolved ``atol``."""
        model = self.model
        rtol = self.rtol
        adjoint = self.adjoint
        dtmax = self.dtmax
        max_steps = self.max_steps
        order = self.order
        factormax = self.factormax
        solver = self.solver

        def _per_cell(C_cell, cond_cell, dt, params, atol):
            # cond_cell has scalar values (vmap stripped the cells axis);
            # wrap each in a length-1 array so ConditionNode can index with
            # loc_idx=0.
            cond_arrays = {name: v[None] for name, v in cond_cell.items()}
            sol = solve_chemistry(
                model,
                C_cell,
                params,
                cond_fn=lambda t: cond_arrays,
                saveat=diffrax.SaveAt(t1=True),
                t0=0.0,
                t1=dt,
                rtol=rtol,
                atol=atol,
                adjoint=adjoint,
                dtmax=dtmax,
                max_steps=max_steps,
                order=order,
                factormax=factormax,
                solver=solver,
            )
            return saved_steps(sol)[1][-1], solve_status(sol)

        vmapped = jax.jit(jax.vmap(_per_cell, in_axes=(0, 0, None, None, None)))
        resolved_atol = self.atol

        def _step(C, cond, dt, params, atol=None):
            # atol is a runtime argument, so a field-scaled floor reuses the
            # compiled step; without one, the resolved floor is used.
            return vmapped(C, cond, dt, params, resolved_atol if atol is None else atol)

        return _step
