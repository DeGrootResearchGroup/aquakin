"""The plant's check that a solve does not end far below zero.

:mod:`aquakin.core.negative_states` decides. A plant's flat state also holds what is
no concentration (a volume, a flow, a controller's integral), so each unit's own
layout says which of its states are concentrations of a species and which are signed.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax.numpy as jnp

from aquakin.core.negative_states import SavedStates, warn_far_below_zero
from aquakin.core.tracing import is_traced
from aquakin.plant.units import unit_model


class SolveStart(NamedTuple):
    """The flat state a plant solve started from, and the tolerances it ran at."""

    y0: Any
    rtol: float
    atol: Any


def check_plant_states(plant, what: str, states, start: SolveStart) -> None:
    """Warn of a concentration that ends far below zero in the saved ``states``.

    Parameters
    ----------
    plant : Plant
        With its state layout built.
    what : str
        The result, as the message names it.
    states : array-like
        The flat plant states, shape ``(n, total_state_size)``.
    start : SolveStart
    """
    if is_traced(states, *start):
        return
    y0 = jnp.asarray(start.y0)
    atol = jnp.broadcast_to(jnp.asarray(start.atol), y0.shape)
    groups = []
    for name in plant._unit_order:
        model = unit_model(plant.units[name])
        at, size = plant._state_layout[name]
        if model is None or not size:
            continue
        columns = slice(at, at + size)
        groups.append(
            SavedStates(
                model,
                states[:, columns],
                y0[columns],
                atol[columns],
                lambda k, name=name: f"unit '{name}'",
                _species_of(plant.units[name], model, size),
            )
        )
    warn_far_below_zero(what, groups, start.rtol)


def _species_of(unit, model, size: int) -> list[str | None]:
    """The species each of ``unit``'s first ``size`` states is a concentration of, by
    its name or the name after the last dot where the unit has several compartments
    (``layer1.X_FeOH3``); ``None`` for a state in another unit than its species' (a
    delay's loads), any other state, and a signed one."""
    found: list[str | None] = []
    for entry in unit.state_layout().entries[:size]:
        species = entry.name.rsplit(".", 1)[-1]
        held = species in model.species_index and entry.unit == model.units_of(species)
        found.append(species if held and not entry.signed else None)
    return found
