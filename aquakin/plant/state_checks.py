"""Checks of a state a plant solver returns as its answer.

:func:`check_returned_state` is the one place the plant's steady solvers
(``steady_state`` and ``run_to_steady_state``) check the state they return:
each check warns about a state the model is not meant to reach (a store past
its declared maximum; a digester whose methane producers are not growing), and
none changes a number.
"""

from __future__ import annotations

import jax.numpy as jnp

from aquakin.core.methanogens import (
    warn_not_growing_producers,
    warn_temperature_blind_digesters,
)
from aquakin.core.populations import warn_past_store_limits
from aquakin.plant.balance import reaction_point_term, unit_terms_at
from aquakin.plant.biogas import is_digester
from aquakin.plant.units import ProcessRateUnit, unit_model


def check_returned_state(
    plant, state, params, t, stacklevel: int, *, temperature: bool = True
) -> None:
    """Check a steady state the plant returns (concrete: both steady solvers
    read its convergence as Python values first).

    Parameters
    ----------
    plant : Plant
        The plant, with its layouts built.
    state : array_like
        The flat plant state returned.
    params : array_like
        The full plant parameter vector it was found at.
    t : float
        The plant time whose inputs the state answers (the steady state's
        influent time, or where a forward run stopped).
    stacklevel : int
        As :func:`warnings.warn`, counted from the caller.
    temperature : bool, optional
        Whether to check the digesters' temperature too. ``False`` for a state
        found with ``Plant.solve``, which checks it at its start.
    """
    states = plant._split_state(jnp.asarray(state))
    places = []
    for name in plant._unit_order:
        unit = plant.units[name]
        model = unit_model(unit)
        if model is not None and plant._is_concentration_unit(unit):
            C = states[name][: model.n_species]
            places.append((f"unit '{name}'", model, C, plant._params_for_unit(name, params)))
    warn_past_store_limits("plant steady state", places, stacklevel=stacklevel + 1)
    places = _digester_places(plant, state, params, t)
    warn_not_growing_producers("plant steady state", places, stacklevel=stacklevel + 1)
    if temperature:
        warn_temperature_blind_digesters("plant steady state", places)


def check_solve_start(plant, y0, params, t0) -> None:
    """Check the start of a dynamic solve (concrete): the temperature its
    digesters run at there.

    Parameters
    ----------
    plant : Plant
        The plant, with its layouts built.
    y0 : array_like
        The flat plant state the solve starts from.
    params : array_like
        The full plant parameter vector.
    t0 : float
        The start of the solve, on the plant's clock.
    """
    warn_temperature_blind_digesters("plant solve", _digester_places(plant, y0, params, t0))


def _digester_places(plant, state, params, t) -> list:
    """The plant's digesters (:func:`~aquakin.plant.biogas.is_digester`) as the
    checks of :mod:`aquakin.core.methanogens` take them, each at the point its
    own rates run at."""
    names = [
        n
        for n in plant._unit_order
        if is_digester(plant.units[n]) and isinstance(plant.units[n], ProcessRateUnit)
    ]
    if not names:
        return []
    points = unit_terms_at(plant, t, state, params, names, reaction_point_term)
    return [(f"unit '{n}'", plant.units[n].model, *points[n], 0) for n in names]
