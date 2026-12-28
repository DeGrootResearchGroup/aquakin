"""The plant a solution is read with: a copy of the plant as it was solved.

A solution's streams, its evaluation and its mass balance are recomputed from
the saved states by the plant's units. The plant a user holds can be edited
after the solve, so a :class:`~aquakin.plant.results.PlantSolution` holds a copy
of the plant it was solved on (:func:`solved_copy`), which no edit reaches, and
every reader takes that copy for the plant it is given (:func:`solved_plant`).

The copy shares what cannot change (the models, the layouts, read-only arrays)
and copies the rest: the units with their settings, the influents, the
connections. Names are not part of what was solved: the registered streams, the
labels and the influent and effluent endpoints are the plant's own, read live, so
a stream named after a solve reads its solution.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING

from aquakin.core.model import CompiledModel
from aquakin.plant.colored import ColoredJacobianManager
from aquakin.plant.derived import detach
from aquakin.plant.errors import WiringError
from aquakin.plant.recycle import RecycleResolver
from aquakin.plant.solve_cache import SolveCache, record_influent, record_settings

if TYPE_CHECKING:
    from aquakin.plant.plant import Plant


def solved_copy(plant: Plant) -> Plant:
    """The copy of ``plant``, as it stands, that its solutions hold.

    One copy serves every solve until the plant is edited, when
    :meth:`~aquakin.plant.solve_cache.SolveCache.invalidate` drops it.

    Parameters
    ----------
    plant : Plant
        The plant, just solved, so its layouts and clock are settled.

    Returns
    -------
    Plant

    Raises
    ------
    WiringError
        If a unit cannot be copied (:func:`deep_copy_unit`).
    """
    cache = plant._solve_cache
    held = cache.solved_copy
    if held is None:
        held = cache.solved_copy = copy_plant(plant, _unit_copy)
    return held


def solved_plant(plant, solution):
    """The plant to read ``solution`` with, for a caller that gave ``plant``.

    Parameters
    ----------
    plant : Plant
        The plant the caller reads the solution through.
    solution : PlantSolution
        The solution.

    Returns
    -------
    Plant
        The copy the solution holds, when it was solved on ``plant``; ``plant``
        itself when the solution holds that very plant (one built by hand).

    Raises
    ------
    ValueError
        If the solution was solved on another plant, whose units would give
        other figures.
    """
    held = solution.plant
    if held is plant:
        return plant
    if held._copied_from is not plant:
        raise ValueError(
            f"this solution was solved on another plant ('{held.name}') than the one it is "
            f"read through ('{plant.name}'): read it through the plant that solved it, or "
            f"through its own copy, solution.plant"
        )
    held.influent_endpoint = plant.influent_endpoint
    held.effluent_endpoint = plant.effluent_endpoint
    return held


def copy_plant(plant: Plant, copy_unit: Callable) -> Plant:
    """A copy of ``plant`` that no edit of it reaches, its units copied by ``copy_unit``.

    Parameters
    ----------
    plant : Plant
        The plant, its layouts and clock settled.
    copy_unit : callable
        ``copy_unit(name, unit)`` returning the copy's own unit.

    Returns
    -------
    Plant
    """
    out = copy.copy(plant)
    out._copied_from = plant
    out.units = {name: copy_unit(name, unit) for name, unit in plant.units.items()}
    out.connections = [
        dataclasses.replace(c, translator=detach(c.translator)) for c in plant.connections
    ]
    out.temperature_model = detach(plant.temperature_model)
    # A series on the plant's own clock is one object in all three.
    held = {
        id(s): detach(s)
        for group in (plant._influents_added, plant._influents_put, plant.influents)
        for s in group.values()
    }
    out.influents = {n: held[id(s)] for n, s in plant.influents.items()}
    out._influents_added = {n: held[id(s)] for n, s in plant._influents_added.items()}
    out._influents_put = {n: held[id(s)] for n, s in plant._influents_put.items()}
    out._insertion_order = list(plant._insertion_order)
    out._unit_order = list(plant._unit_order)
    out._units_as_built = dict(plant._units_as_built)
    out._derived_units = set(plant._derived_units)
    out._derived_settings = dict(plant._derived_settings)
    out._unit_groups = {n: placed.on_its_own() for n, placed in plant._unit_groups.items()}
    out._parameter_defaults = dict(plant._parameter_defaults)
    # Its own programs and patterns, and the verdicts the solve reached, which
    # say whether a reconstruction may reuse the recycle maps.
    out._solve_cache = SolveCache()
    out._solve_cache.accepted = dict(plant._solve_cache.accepted)
    out._colored = ColoredJacobianManager(out)
    out._recycle = RecycleResolver(out)
    out._recycle.take_verdicts(plant._recycle)
    out.__dict__.pop("_params_unit_cache", None)
    record_settings(out)
    for name in out._influents_put:
        record_influent(out, name)
    # Its influents are on the clock already.
    out._time_unit_key = out._clock_inputs()
    return out


def _unit_copy(name: str, unit):
    """A copy of a unit that no edit of the original reaches.

    A dataclass unit has its settings copied (:func:`~aquakin.plant.derived.detach`).
    Any other unit is copied deeply (:func:`deep_copy_unit`).
    """
    if dataclasses.is_dataclass(unit):
        return detach(unit)
    return deep_copy_unit(name, unit)


def deep_copy_unit(name: str, unit):
    """A deep copy of a unit that is not a dataclass, its models shared.

    A unit that cannot be copied is refused, never shared instead: an edit of it
    would then reach the copy.

    Raises
    ------
    WiringError
        If the unit cannot be copied.
    """
    models = {id(v): v for v in vars(unit).values() if isinstance(v, CompiledModel)}
    try:
        return copy.deepcopy(unit, models)
    except Exception as exc:
        raise WiringError(
            f"unit '{name}' ({type(unit).__name__}) cannot be copied ({exc}), so its plant's "
            f"solutions could not be read once it is edited. Make the unit a dataclass, or "
            f"define its __deepcopy__."
        ) from exc
