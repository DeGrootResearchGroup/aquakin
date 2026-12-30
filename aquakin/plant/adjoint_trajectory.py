"""The adjoint trajectory of a plant output: how each unit's state at an earlier time moves it.

:func:`adjoint_trajectory` (bound as :meth:`Plant.adjoint_trajectory`) runs the
plant's stable discrete adjoint once (:func:`~aquakin.esdirk_adjoint_trajectory`)
and returns ``lam(t) = dg/dy(t)``: the derivative of an output ``g`` at the end
of the run with respect to the whole plant state at each requested earlier
time. Split by unit, it is an influence map over the flowsheet and over time:
for example, how many days pass before a change in the digester reaches the
effluent ammonia through the reject water.

The function takes the plant as its first argument and is bound onto
:class:`Plant` as a method (see ``plant.py``); the first argument keeps the
name ``self`` for that reason.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp

from aquakin.integrate._common import (
    DifferentiationConfig,
    IntegratorConfig,
    friendly_solve_errors,
)
from aquakin.integrate._config import (
    DTMAX_PLANT_INTEGRATOR,
    STABLE_REVERSE_DIFF,
    refuse_stable_dtmax,
    stable_adjoint_step_budget,
)
from aquakin.integrate._solver import configured_solver
from aquakin.plant.dynamic_solve import (
    _native_window,
    _solve_start,
    _stable_jacobian_builder,
    _window_events,
)
from aquakin.plant.negative_check import SolveStart, check_plant_states

# The keywords of :meth:`Plant.solve` this method takes, with their defaults.
_SOLVE_OPTIONS = {
    "rtol": 1e-6,
    "atol": None,
    "integrator": IntegratorConfig(),
    "diff": DifferentiationConfig(),
    "time_unit": None,
}


@dataclass(frozen=True)
class PlantAdjointTrajectory:
    """The adjoint trajectory of a plant output, from :meth:`Plant.adjoint_trajectory`.

    ``lam[i]`` is the derivative of the output at the end of the run with
    respect to the flat plant state at ``t[i]``. With several outputs every
    array gains a leading axis, one row per output, in the order given.

    Attributes
    ----------
    t : jnp.ndarray
        The requested times, shape ``(n_obs,)``, in the unit they were given in.
    states : jnp.ndarray
        The plant state at ``t``, shape ``(n_obs, n_states)``.
    lam : jnp.ndarray
        The adjoint at ``t``, shape ``(n_obs, n_states)`` or
        ``(m, n_obs, n_states)``.
    y0_grad : jnp.ndarray
        The derivative of the output with respect to the initial state, shape
        ``(n_states,)`` or ``(m, n_states)``.
    params_grad : jnp.ndarray
        The derivative of the output with respect to the flat parameter vector,
        shape ``(n_params,)`` or ``(m, n_params)``.
    plant : Plant
        The plant, whose state layout :meth:`by_unit` reads.
    """

    t: jnp.ndarray
    states: jnp.ndarray
    lam: jnp.ndarray
    y0_grad: jnp.ndarray
    params_grad: jnp.ndarray
    plant: Any = field(repr=False)

    def by_unit(self) -> dict[str, jnp.ndarray]:
        """``lam`` split by unit, as :meth:`Plant.states_by_unit` splits a state.

        Returns
        -------
        dict
            ``{unit_name: array}``, each of shape ``lam.shape[:-1] +
            (unit.state_size,)``: entry ``[..., i, j]`` is the derivative of the
            output with respect to the unit's state entry ``j`` at ``t[i]``.
        """
        lead = self.lam.shape[:-1]
        flat = self.lam.reshape((-1, self.lam.shape[-1]))
        split = jax.vmap(self.plant.states_by_unit)(flat)
        return {name: v.reshape(lead + v.shape[1:]) for name, v in split.items()}


def _output_cotangent(plant, output, y0):
    """The cotangent of the final plant state for ``output``.

    A ``(unit, state name)`` pair is the unit vector on that state entry; a
    sequence of pairs stacks one row per pair; a callable is passed on as is
    (its gradient at the final state is taken by the adjoint).
    """
    if callable(output):
        return output
    pairs = [output] if isinstance(output, tuple) else list(output)
    if not pairs:
        raise ValueError("output names no state: give a (unit, state name) pair or a list of them.")
    zeros = jnp.zeros_like(y0)
    rows = []
    for pair in pairs:
        if not (isinstance(pair, tuple) and len(pair) == 2):
            raise TypeError(
                f"an output is a (unit, state name) pair or a callable of the final state; got {pair!r}."
            )
        unit, name = pair
        rows.append(plant.state_from_named({unit: {name: 1.0}}, base=zeros))
    return rows[0] if isinstance(output, tuple) else jnp.stack(rows)


def _check_options(solve_options):
    """The solve options with their defaults, refusing one this method does not take.

    Raises
    ------
    TypeError
        If an option is not one of ``rtol``, ``atol``, ``integrator``,
        ``diff``, ``time_unit``.
    ValueError
        If ``diff`` is not the reverse stable adjoint, or ``integrator`` caps
        the step (``dtmax``).
    """
    unknown = sorted(set(solve_options) - set(_SOLVE_OPTIONS))
    if unknown:
        raise TypeError(
            f"adjoint_trajectory got unexpected options {unknown}; it takes "
            f"{sorted(_SOLVE_OPTIONS)} (as for Plant.solve)."
        )
    opts = {**_SOLVE_OPTIONS, **solve_options}
    diff = opts["diff"].validated()
    if diff.mode != "reverse" or diff.method != "stable":
        raise ValueError(
            "adjoint_trajectory is the stable discrete adjoint; pass "
            f"{STABLE_REVERSE_DIFF} (its default) or leave diff= out."
        )
    refuse_stable_dtmax(opts["integrator"].dtmax, DTMAX_PLANT_INTEGRATOR, offer_through_solve=False)
    return opts


def adjoint_trajectory(
    self,
    output: tuple[str, str] | Sequence[tuple[str, str]] | Callable,
    t_span: tuple[float, float],
    t_eval: jax.typing.ArrayLike,
    params: jax.typing.ArrayLike | None = None,
    *,
    y0: jax.typing.ArrayLike | None = None,
    **solve_options,
) -> PlantAdjointTrajectory:
    """How the plant state at each earlier time influences an output at the end of the run.

    Returns the adjoint (costate) trajectory ``lam(t) = dg/dy(t)`` of an output
    ``g`` read at ``t_span[1]``: entry ``j`` of ``lam`` at time ``t`` is how
    much a change in state entry ``j`` at ``t`` moves the output. Split by unit
    (:meth:`PlantAdjointTrajectory.by_unit`), it shows how strongly, and after
    what delay, each unit's state reaches the output. One forward solve and
    one backward sweep of the stable discrete adjoint give the whole
    trajectory, plus the gradients with respect to the parameters and the
    initial state; it is the exact derivative of the discrete solve, finite
    for a stiff plant with no step cap.

    Parameters
    ----------
    output : tuple, sequence of tuple, or callable
        The output at the end time: a ``(unit, state name)`` pair (for example
        ``("tank5", "SNH")``), a list of pairs for several outputs from one
        forward solve, or a callable ``g(y)`` of the flat final plant state
        returning a scalar (or a vector, one output per entry).
    t_span : (float, float)
        ``(t_start, t_end)``, as for :meth:`solve`; the output is read at
        ``t_end``.
    t_eval : jax.typing.ArrayLike
        The times at which to report ``lam``: strictly ascending, within
        ``t_span``. ``t_start`` gives the initial-state gradient, ``t_end``
        the output's own cotangent. The solve lands a step on each.
    params : jax.typing.ArrayLike, optional
        Flat plant parameter vector. Defaults to :meth:`default_parameters`.
    y0 : jax.typing.ArrayLike, optional
        Initial state. Defaults to the per-unit initial states.
    **solve_options
        ``rtol``, ``atol``, ``integrator``, ``diff`` and ``time_unit``, as for
        :meth:`solve`. ``diff`` must be the reverse stable adjoint (its
        default). The forward step count is bounded by the smaller of the
        integrator's ``max_steps`` and the ``diff``'s ``adjoint_max_steps``,
        and ``adjoint_low_memory`` replays each forward step in the backward
        pass for its stages instead of saving them.

    Returns
    -------
    PlantAdjointTrajectory

    Raises
    ------
    TypeError
        If an option is not one of those above, or an output is not a pair or
        a callable.
    ValueError
        If ``diff`` is not the stable reverse adjoint, ``integrator`` sets
        ``dtmax``, ``t_eval`` is outside ``t_span`` or not ascending, or the
        plant has located events (an SBR cycle).
    UnknownUnitError, KeyError
        If an output names a unit or state that does not exist.
    """
    opts = _check_options(solve_options)
    integrator = opts["integrator"]
    rtol, atol = integrator.tolerances(opts["rtol"], opts["atol"])
    self = self._solution_plant()  # the plant as it stands, compiled
    params, y0, atol = _solve_start(self, params, y0, atol, rtol)
    t0, t1, t_eval_native, time_factor = _native_window(
        self, t_span, t_eval, opts["time_unit"], None
    )
    if _window_events(self, None, t0, t1, time_factor, params) is not None:
        raise ValueError(
            "adjoint_trajectory does not support a plant with located events "
            "(an SBR cycle): the discrete adjoint runs one unsegmented solve."
        )
    self._run_one_time_guards(t0, params, y0)
    cotangent = _output_cotangent(self, output, y0)
    jac_builder = _stable_jacobian_builder(self, y0, t0, rtol, atol, integrator.colored_jacobian)
    with friendly_solve_errors(what="plant adjoint trajectory"):
        traj = self._esdirk_stable_adjoint(
            y0,
            params,
            t0,
            t1,
            t_eval_native,
            cotangent=cotangent,
            rtol=rtol,
            atol=atol,
            max_steps=stable_adjoint_step_budget(
                integrator.max_steps, opts["diff"].adjoint_max_steps
            ),
            jacobian_builder=jac_builder,
            solver=configured_solver(integrator),
            factormax=integrator.factormax,
            order=int(integrator.order),
            low_memory=bool(opts["diff"].adjoint_low_memory),
        )
    check_plant_states(self, "plant adjoint trajectory", traj.states, SolveStart(y0, rtol, atol))
    return PlantAdjointTrajectory(
        t=traj.t / time_factor,
        states=traj.states,
        lam=traj.lam,
        y0_grad=traj.y0_grad,
        params_grad=traj.params_grad,
        plant=self,
    )
