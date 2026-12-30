"""The plant a solution is read with: the compiled plant it was solved on.

A solution's streams, its evaluation and its mass balance are recomputed from
the saved states by the plant's units. The plant a user holds can be edited
after the solve, so a :class:`~aquakin.plant.results.PlantSolution` holds the
:class:`~aquakin.plant.compiled.CompiledPlant` that solved it, which no edit
reaches, and every reader takes that one for the plant it is given
(:func:`solved_plant`). Names are not part of what was solved: the registered streams, the
labels and the influent and effluent endpoints are the plant's own, read live, so
a stream named after a solve reads its solution.
"""

from __future__ import annotations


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
    CompiledPlant
        The one the solution holds, compiled from ``plant`` or ``plant`` itself.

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
            f"through its own, solution.plant"
        )
    held.influent_endpoint = plant.influent_endpoint
    held.effluent_endpoint = plant.effluent_endpoint
    return held
