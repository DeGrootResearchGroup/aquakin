"""Checks of a state a plant solver returns as its answer.

:func:`check_returned_state` is the one place the plant's steady solvers
(``steady_state`` and ``run_to_steady_state``) check the state they return:
each check warns about a state the model is not meant to reach, and none
changes a number. It skips a traced state, which has no value to read.
"""

from __future__ import annotations

import jax.numpy as jnp

from aquakin.core.populations import warn_past_store_limits
from aquakin.core.tracing import is_traced
from aquakin.plant.units import unit_model


def check_returned_state(plant, state, params, stacklevel: int) -> None:
    """Check a concrete steady state the plant returns.

    Parameters
    ----------
    plant : Plant
        The plant, with its layouts built.
    state : array_like
        The flat plant state returned.
    params : array_like
        The full plant parameter vector it was found at.
    stacklevel : int
        As :func:`warnings.warn`, counted from the caller.
    """
    if is_traced(state) or is_traced(params):
        return
    states = plant._split_state(jnp.asarray(state))
    places = []
    for name in plant._unit_order:
        unit = plant.units[name]
        model = unit_model(unit)
        if model is not None and plant._is_concentration_unit(unit):
            C = states[name][: model.n_species]
            places.append((f"unit '{name}'", model, C, plant._params_for_unit(name, params)))
    warn_past_store_limits("plant steady state", places, stacklevel=stacklevel + 1)
