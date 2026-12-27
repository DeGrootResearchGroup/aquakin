"""Which solids of a model precipitate only onto themselves.

A kinetic mineral of a ``precipitation:`` block precipitates at a rate
proportional to the solid already present, so with none of it the rate is
exactly zero however supersaturated the water is. Its species carries a small
``default_concentration``, the seed, for that reason. What builds a state from
nothing (every unlisted species at 0) uses :func:`seeded_solids` to keep it.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

import jax
import numpy as np

from aquakin.core.per_model import per_model

if TYPE_CHECKING:
    from aquakin.core.model import CompiledModel


def seeded_solids(model: CompiledModel, consuming: str | None = None) -> tuple[str, ...]:
    """The species that precipitate only onto solid already present.

    They are read off the reactions, since a ``precipitation:`` block need not
    name a mineral's solid: a reaction whose rate reads a kinetic mineral's
    supersaturation (``R_<name>``) and a species it produces precipitates that
    species onto itself. A ``mode: equilibrium`` mineral has no such rate and
    forms from nothing.

    Parameters
    ----------
    model : CompiledModel
    consuming : str, optional
        Keep only the solids whose precipitation consumes this species.

    Returns
    -------
    tuple of str
        Species names, in the model's order; empty for a model without
        kinetic minerals.
    """
    solids = set()
    for row, produced in _self_precipitation(model):
        if consuming is None or row[model.species_index[consuming]] < 0.0:
            solids |= produced
    return tuple(s for s in model.species if s in solids)


def precipitation_use(model: CompiledModel, solid: str) -> dict[str, float]:
    """What forming one unit of a seeded solid consumes, by species.

    Parameters
    ----------
    model : CompiledModel
    solid : str
        One of :func:`seeded_solids`.

    Returns
    -------
    dict of str to float
        The amount of each species consumed, positive, in its own unit.
    """
    index = model.species_index
    for row, produced in _self_precipitation(model):
        if solid in produced:
            made = row[index[solid]]
            return {s: float(-row[i] / made) for s, i in index.items() if row[i] < 0.0}
    raise ValueError(f"'{solid}' does not precipitate onto itself in model '{model.name}'")


# Every solve asks, and evaluating a large model's stoichiometry takes about 0.1 s.
# Read through :func:`~aquakin.core.per_model.per_model`.
_REACTIONS: dict[int, tuple[weakref.ref, list]] = {}


def _self_precipitation(model: CompiledModel) -> list[tuple[np.ndarray, set[str]]]:
    """Each reaction that precipitates a kinetic mineral onto itself, as its
    stoichiometry (at the default parameters) and the solids it forms."""
    return per_model(_REACTIONS, model, lambda: _find_self_precipitation(model))


def _find_self_precipitation(model: CompiledModel) -> list[tuple[np.ndarray, set[str]]]:
    """:func:`_self_precipitation`, worked out."""
    drivers = {
        f"R_{field[3:]}"
        for field in model.derived_fields
        if field.startswith("SI_") and f"R_{field[3:]}" in model.derived_fields
    }
    reactions = []
    if drivers:
        # A model's first solve may run inside an outer trace.
        with jax.ensure_compile_time_eval():
            stoich = np.asarray(model.compute_stoich(model.default_parameters()))
        index = model.species_index
        for row, rate in zip(stoich, model.rate_asts, strict=True):
            if not drivers.isdisjoint(rate.condition_names()):
                produced = {s for s in rate.species() if row[index[s]] > 0.0}
                reactions.append((row, produced))
    return reactions
