"""The check of a plant's steady state, apart from the search or the run that found it.

:func:`check_found_state` gives a converged :class:`~aquakin.plant.results.SteadyStateResult`
its ``check`` (:mod:`aquakin.integrate.steady_check`), and takes ``converged`` back where the
check failed.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.tracing import is_traced
from aquakin.integrate._solver import native_units_per_day
from aquakin.integrate.checks import warn_failed
from aquakin.integrate.steady_check import SteadyCase, check_steady, lifted, sizes

if TYPE_CHECKING:
    from aquakin.plant.results import SteadyStateResult


def rates_at(plant, state, params, influent_time: float, design=None, *, jacobian: bool = True):
    """``dy/dt`` of ``plant`` at ``state`` with its influents held, and its Jacobian.

    Compiled once per plant, whatever the time, parameters and overrides.

    Parameters
    ----------
    plant : CompiledPlant
    state : array-like
        Shape ``(n_state,)``.
    params : jnp.ndarray
        The full parameter vector.
    influent_time : float
        When the influents are read.
    design : dict, optional
        The influent override (``steady_state(design=...)``).
    jacobian : bool
        Whether to form the Jacobian too.

    Returns
    -------
    jnp.ndarray or tuple of jnp.ndarray
        ``dy/dt``, or ``(dy/dt, d(dy/dt)/dy)``.
    """

    def rate(y, t, params_, design_):
        return plant._rhs(t, y, params_, design=design_)

    def both(y, *given):
        return rate(y, *given), jax.jacfwd(rate)(y, *given)

    at = plant._solve_cache.built(
        "steady_jit", ("rates", jacobian), partial(jax.jit, both if jacobian else rate)
    )
    return at(jnp.asarray(state), jnp.asarray(influent_time, dtype=float), params, design)


def check_found_state(
    plant,
    result: SteadyStateResult,
    start,
    at: tuple[jnp.ndarray, float, dict | None],
    clamped: bool | tuple[bool, ...],
    *,
    found: tuple | None = None,
    said: bool = False,
    remedy: str,
) -> None:
    """Check the steady state in ``result``, set its ``check``, and warn if it failed.

    A result that is not converged is left as it is: its search already says that the
    state is not a steady one. So is one under a ``jit``, ``grad`` or ``vmap`` trace, which
    has no value to check.

    Parameters
    ----------
    plant : CompiledPlant
        The plant that was solved.
    result : SteadyStateResult
        Changed in place.
    start : array-like
        The state it was sought from, shape ``(n_state,)``.
    at : tuple
        ``(params, influent_time, design)`` it was sought at.
    clamped : bool or tuple of bool
        The states that cannot be negative; ``True`` for all.
    found : tuple of array-like, optional
        ``(dy/dt, Jacobian)`` at the state, where the search has them.
    said : bool
        Whether a warning has already said that the state is not at rest.
    remedy : str
        What the warning advises, a sentence.

    Warns
    -----
    CheckWarning
    """
    if is_traced(result.state, result.converged, start, *jax.tree_util.tree_leaves(at)):
        return
    if not bool(result.converged):
        return
    state, start = np.asarray(result.state), np.asarray(start, dtype=float)
    blocks = [np.asarray(i) for i in plant.states_by_unit(jnp.arange(state.size)).values()]
    blocks = [i for i in blocks if i.size]
    signless = np.broadcast_to(np.asarray(clamped), state.shape)
    seen_from = lifted(state, start, sizes(state, start, blocks), signless)
    if found is None or not np.array_equal(seen_from, state):
        _, jacobian = rates_at(plant, seen_from, *at)
        rate = rates_at(plant, state, *at)[0]
    else:
        rate, jacobian = found
    report = check_steady(
        SteadyCase(
            state=state,
            start=start,
            rate=np.asarray(rate),
            jacobian=np.asarray(jacobian),
            rates=lambda y: np.asarray(rates_at(plant, y, *at, jacobian=False)),
            per_day=native_units_per_day(plant.time_unit),
            name=plant._describe_state_index,
            blocks=blocks,
            clamped=signless,
        )
    )
    result.check = report
    if report.status != "failed":
        return
    result.converged = False
    stays = next(f for f in report.findings if f.name == "stays put")
    if not (said and stays.status != "failed"):
        warn_failed(f"The steady state found ({result.method})", report, remedy)
