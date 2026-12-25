"""Which solids of a model precipitate only onto themselves.

A kinetic mineral of a ``precipitation:`` block precipitates at a rate
proportional to the solid already present, so with none of it the rate is
exactly zero however supersaturated the water is. Its species carries a small
``default_concentration``, the seed, for that reason. What builds a state from
nothing (every unlisted species at 0) uses :func:`seeded_solids` to keep it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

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
    drivers = {
        f"R_{field[3:]}"
        for field in model.derived_fields
        if field.startswith("SI_") and f"R_{field[3:]}" in model.derived_fields
    }
    if not drivers:
        return ()
    stoich = np.asarray(model.compute_stoich(model.default_parameters()))
    index = model.species_index
    solids = set()
    for row, rate in zip(stoich, model.rate_asts, strict=True):
        if drivers.isdisjoint(rate.condition_names()):
            continue
        if consuming is not None and not row[index[consuming]] < 0.0:
            continue
        solids |= {s for s in rate.species() if row[index[s]] > 0.0}
    return tuple(s for s in model.species if s in solids)
