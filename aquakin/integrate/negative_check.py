"""The reactors' check that a solve does not end far below zero.

:mod:`aquakin.core.negative_states` decides; every reactor's ``solve`` and
``solve_sensitivity`` hands it the states it returns, with the tolerances it ran at.
"""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp

from aquakin.core.negative_states import SavedStates, warn_far_below_zero
from aquakin.integrate._config import SolverAttributes
from aquakin.integrate._solver import state_scaled_atol


def check_saved_states(
    reactor: SolverAttributes,
    what: str,
    start,
    states,
    where: Callable[[int], str] = lambda k: "",
) -> None:
    """Warn of a concentration that ends far below zero in what ``reactor`` returns.

    Parameters
    ----------
    reactor : SolverAttributes
        The reactor, whose model and tolerances the solve ran with.
    what : str
        The result, as the message names it.
    start : array-like
        The composition or profile the solve started from, its last axis the species.
    states : array-like
        The saved ones, shape ``(n_t, *start.shape)``.
    where : callable, optional
        ``where(k)`` names place ``k`` of a profile.
    """
    start = jnp.asarray(start)
    atol = state_scaled_atol(reactor.atol, start, reactor.atol_reference_scale)
    group = SavedStates(reactor.model, states, start, jnp.broadcast_to(atol, start.shape), where)
    warn_far_below_zero(what, [group], reactor.rtol)
