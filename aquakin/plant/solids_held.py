"""The suspended solids a plant holds, and how much they change over a run.

Sludge production is what is wasted plus what accumulates: over a week of rain
or storm a plant sends solids out, or stores them, that no wastage stream shows.
The solids are read from each unit's declared state layout, so a tank, a settler
layer, a storage tank, a biofilm and a digester count alike, each at the volume
it holds at that moment.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from aquakin.plant._constants import model_tss_grams, per_day
from aquakin.plant.state_layout import layout_inventory
from aquakin.plant.units import unit_model

if TYPE_CHECKING:
    from aquakin.plant.plant import Plant
    from aquakin.plant.results import PlantSolution


def solids_held(plant: Plant, solution: PlantSolution, params: jnp.ndarray) -> jnp.ndarray:
    """The suspended solids held in every unit of the plant at each saved time.

    Parameters
    ----------
    plant : Plant
        The plant the solution was solved on.
    solution : PlantSolution
        The solution.
    params : jnp.ndarray
        The plant's parameters in the run.

    Returns
    -------
    jnp.ndarray
        Solids (g TSS), shape ``(n_t,)``. A unit whose model has no suspended
        solids holds none.
    """
    total = jnp.zeros(jnp.shape(solution.t))
    for name, unit in plant.units.items():
        model = unit_model(unit)
        layout = unit.state_layout()
        if model is None or not layout.compartments:
            continue
        try:
            per_unit = model_tss_grams(jnp.eye(len(model.species)), model)
        except ValueError:  # the model has no suspended solids
            continue
        unit_params = plant._params_for_unit(name, params)

        def held(state, unit=unit, layout=layout, model=model, p=unit_params, tss=per_unit):
            volumes = unit.compartment_volumes(state, p)
            return layout_inventory(layout, model.species, state, volumes, {"TSS": tss})["TSS"]

        total = total + jax.vmap(held)(solution.unit_state(name))
    return total


def solids_storage_change(plant: Plant, solution: PlantSolution, params: jnp.ndarray) -> float:
    """The mean rate at which the solids held in the plant grow over a solution.

    Parameters
    ----------
    plant, solution, params
        As for :func:`solids_held`.

    Returns
    -------
    float
        Solids at the last saved time less those at the first, over the time
        between (kg TSS/d); negative when the plant loses solids. Zero for a
        solution of one saved time, such as a steady state.
    """
    t = solution.t_native
    span = float(t[-1] - t[0])
    if span <= 0.0:
        return 0.0
    held = solids_held(plant, solution, params)
    rate = jnp.asarray(per_day((held[-1] - held[0]) / span, plant.time_unit))
    return float(rate) * 1e-3
