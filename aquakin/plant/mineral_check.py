"""The plant's check for a mineral that had no solid to grow on.

:mod:`aquakin.core.absent_minerals` decides, from the plant's own right-hand
side: every unit that holds the solid is a place, a layered settler's layers
included, so a mineral that is supersaturated in one tank and dissolves on its
way round the recycle is not reported.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from aquakin.core.absent_minerals import (
    SolidEntries,
    absent_minerals,
    growth_probe,
    solid_entries,
    warn_absent_minerals,
)
from aquakin.plant.units import unit_model


def _plant_solids(plant) -> list[SolidEntries]:
    """Each seeded solid's entries over the plant, for every model in it.

    A state entry is a species' by its name, or by the name after the last dot
    where a unit has several compartments (``layer1.X_FeOH3``).
    """
    units: dict[int, list[str]] = {}
    models = {}
    for name in plant._unit_order:
        model = unit_model(plant.units[name])
        if model is not None:
            models[id(model)] = model
            units.setdefault(id(model), []).append(name)

    def locate_in(names):
        # Only these units are asked for their state's names, and only when the
        # model has a seeded solid: a unit without a model may not name its own.
        return lambda species: [
            (f"unit '{name}'", start + i)
            for name in names
            for start, size in [plant._state_layout[name]]
            if size
            for i, entry in enumerate(plant.units[name].state_names()[:size])
            if entry.rsplit(".", 1)[-1] == species
        ]

    return [e for key, m in models.items() for e in solid_entries(m, locate_in(units[key]))]


def check_plant_minerals(plant, what: str, t, states, params, design: dict | None = None) -> None:
    """Warn of a mineral absent from the plant that a trace would grow into.

    Parameters
    ----------
    plant : Plant
        With its state and parameter layouts built.
    what : str
        The result, as the message names it.
    t : array-like
        The saved times in the plant's own unit, shape ``(n,)``: the times the
        influents are read at.
    states : array-like
        The flat plant states, shape ``(n, total_state_size)``.
    params : array-like
        The full parameter vector of the run.
    design : dict, optional
        The run's ``design`` overrides (:meth:`Plant.steady_state`).
    """
    entries = _plant_solids(plant)
    if not entries:
        return

    def probe():
        key = ("absent_minerals", design is not None)
        compiled = None if design is not None else plant._solve_cache.get("jit", key)
        if compiled is None:
            compiled = growth_probe(
                lambda t, y, args: plant._rhs(t, y, args[0], design=args[1]), entries
            )
            if design is None:
                plant._solve_cache.put("jit", key, compiled)
        return compiled

    found = absent_minerals(entries, np.asarray(t), jnp.asarray(states), (params, design), probe)
    warn_absent_minerals(what, found, plant.time_unit)
