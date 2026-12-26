"""The oxygen that aeration transfers into each tank of a solved plant.

The mass balance's COD leaving "as gas" is net of the nitrogen that nitrification
oxidized and denitrification reduced, so it is not this figure. What is given
here is the aeration term of each tank's own right-hand side, over its volume.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp

from aquakin.plant._constants import dissolved_oxygen
from aquakin.plant.balance import unit_terms
from aquakin.plant.biogas import per_day_factor
from aquakin.plant.units import OxygenTransferUnit, ReactionBalanceUnit, stream_model
from aquakin.utils.composition import canonical_content
from aquakin.utils.unit_convert import conversion_factor

if TYPE_CHECKING:
    from aquakin.core.model import CompiledModel
    from aquakin.plant.plant import Plant
    from aquakin.plant.results import PlantSolution


def oxygen_transferred(plant: Plant, solution: PlantSolution, params=None) -> tuple:
    """The oxygen transferred into each aerated tank at every saved time.

    A tank whose ``Aeration`` moves a species other than its model's oxygen (one
    set up to strip a gas) transfers none and is left out by name. A model without
    a composition table does not say which species its oxygen is, so there the
    aerated species is taken as the oxygen.

    Parameters
    ----------
    plant : Plant
        The plant that was solved.
    solution : PlantSolution
        Its solution.
    params : array-like, optional
        The parameter vector it was solved with (the plant's defaults if omitted).

    Returns
    -------
    rates : dict of str to jnp.ndarray
        ``{tank: kg O₂/d}``, each of shape ``(n_t,)``, for every tank that is
        aerated at some saved time. Each is kLa·(saturation − oxygen)·volume at
        the kLa the tank receives, so ``alpha``, the temperature correction and
        a controller's output are in it. It is negative while the oxygen is
        above saturation.
    notes : list of str
        Each aerated tank left out, and why: its ``Aeration`` moves something
        else, or the unit its model declares for oxygen cannot be read.
    """
    params = plant.default_parameters() if params is None else params
    names = [
        name
        for name, unit in plant.units.items()
        if isinstance(unit, OxygenTransferUnit) and isinstance(unit, ReactionBalanceUnit)
    ]
    terms = unit_terms(plant, solution, params, names, _oxygen_rate)
    days = per_day_factor(plant)
    out, notes = {}, []
    for name, rates in terms.items():
        aerated = jnp.any(rates != 0.0, axis=0)
        if not bool(jnp.any(aerated)):
            continue
        species = int(jnp.argmax(aerated))
        try:
            model = stream_model(plant.units[name], name, "convert the oxygen it transfers")
            grams = _grams_of_oxygen(model, species)
        except ValueError as err:
            notes.append(f"oxygen transferred: '{name}' not counted: {err}")
            continue
        out[name] = rates[:, species] * grams * days / 1000.0
    return out, notes


def _oxygen_rate(unit, t, state, inputs, signals, params):
    """A tank's oxygen transfer, amount per plant time unit, on the aerated species."""
    oxygen, _ = unit.oxygen_transfer(t, state, inputs, params, signals)
    return oxygen * unit.reaction_volumes(state, params)


def _grams_of_oxygen(model: CompiledModel, species: int) -> float:
    """Grams of O₂ in one unit of the model's oxygen species: the COD it
    offsets, where the model's composition table gives it, else from its unit.
    Raises ``ValueError`` for a species that is not the model's oxygen, or a unit
    that cannot be read as oxygen."""
    name, oxygen = model.species[species], dissolved_oxygen(model)
    if oxygen is not None and name != oxygen:
        raise ValueError(f"its Aeration moves '{name}', not the model's oxygen '{oxygen}'")
    try:
        offset = -float(canonical_content(model, "COD")[species])
    except KeyError:  # no composition table
        offset = 0.0
    if offset > 0.0:
        return offset
    unit = model.species_units.get(name) or ""
    factor = conversion_factor(unit, "gO2/m3")
    if factor is None:
        raise ValueError(f"the unit '{unit}' of '{name}' in model '{model.name}' cannot be read")
    return factor
