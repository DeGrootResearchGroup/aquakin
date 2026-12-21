"""The parameter vector a plant solution is read at.

A :class:`~aquakin.plant.results.PlantSolution` keeps the full parameter vector
its solve ran with (``solution.params``). Everything that reads a solution
(its streams, the evaluation, the sludge figures, the mass balance, a save)
reads it at that vector, through :func:`solution_parameters`: omitting
``params`` takes the stored one, and an explicit ``params`` must be the same,
because a solution read at other parameters (another wastage flow, another
kLa) gives figures of a run that never happened. A solution that holds no
vector (built by hand, or read from a save that did not record one) needs
``params``; it is never read at the plant's defaults in silence.
"""

from __future__ import annotations

import numpy as np

from aquakin.core.tracing import is_traced

#: The relative difference under which a given parameter counts as the stored
#: one: a vector that went through a file (``repr`` floats) or a by-name lookup
#: comes back bit for bit, so this only absorbs the last bit of arithmetic.
_RTOL = 1e-12


def solution_parameters(plant, solution, params=None):
    """The full parameter vector to read ``solution`` of ``plant`` at.

    Parameters
    ----------
    plant : Plant
        The plant the solution came from.
    solution : PlantSolution
        A solution of ``plant``; ``solution.params`` is the vector it was
        solved with, or ``None`` when it holds none.
    params : array-like, optional
        The parameter vector to read it at (a kinetic-only vector is padded as
        a solve pads it). Omitted: the solution's own.

    Returns
    -------
    jnp.ndarray
        The full parameter vector, ``(n_params,)``.

    Raises
    ------
    ValueError
        If ``params`` is omitted and the solution holds no parameter vector,
        the stored vector no longer fits the plant (its parameters changed
        since the solve), or ``params`` differs from the vector the solution was
        solved with (the first differing parameter is named, with both values). Under a JAX
        trace the values cannot be compared, so a traced vector is taken as
        given.
    """
    stored = None if solution.params is None else _stored_parameters(plant, solution.params)
    if params is None:
        if stored is None:
            raise ValueError(
                "this solution does not hold the parameter vector it was solved with "
                "(it was built by hand, or read from a save that did not record it): "
                "pass the vector it was solved with as params="
            )
        return stored
    given = plant._coerce_params(params)
    if stored is not None and not is_traced(stored, given):
        _refuse_other_parameters(plant, np.asarray(stored), np.asarray(given))
    return given


def _stored_parameters(plant, stored):
    """The solution's stored vector as a full one of the plant's (a vector given
    by hand may be kinetic-only), refused when it fits the plant no longer."""
    try:
        return plant._coerce_params(stored)
    except ValueError:
        raise ValueError(
            f"the solution was solved with {np.size(stored)} parameters and the plant now has "
            f"{len(plant.parameter_names())}: the plant's parameters changed since the solve "
            f"(a unit or a setpoint added); solve it again"
        ) from None


def _refuse_other_parameters(plant, stored: np.ndarray, given: np.ndarray) -> None:
    """Raise if ``given`` is not the vector ``stored`` the solution was solved
    with, naming the first parameter that differs."""
    same = np.isclose(given, stored, rtol=_RTOL, atol=0.0) | (np.isnan(given) & np.isnan(stored))
    if same.all():
        return
    i = int(np.flatnonzero(~same)[0])
    name = plant.parameter_names()[i]
    raise ValueError(
        f"the solution was solved with different parameters: {name} is {float(stored[i])!r} "
        f"in the solve and {float(given[i])!r} in params. Omit params to read it at the ones "
        f"it was solved with, or solve again with these"
    )
