"""What crosses a plant's boundary at one instant: the mass balance's flux terms.

The mass balance (:mod:`aquakin.plant.balance`) closes inventory against what
entered and left the plant. Everything it integrates over time is one of the
:class:`BoundaryTerms` read here at one ``(t, state)``:

- each influent's stream and each dosing unit's dose flow (what entered);
- every unit output stream (the terminal ones are what left);
- each reactive unit's reaction term and the volumes it acts on, each aerated
  unit's oxygen and co-stripped gas transfer, and what each unit vents through
  its own gas phase (the gas terms).

:func:`boundary_terms_at` reads them all from one
:func:`~aquakin.plant.unit_sweep.unit_sweep`, the evaluation the plant's
right-hand side makes, so each unit is evaluated with the inputs and signals
the solve gave it, by the unit's own methods: nothing here re-derives what a
unit does. :func:`boundary_terms` is the same over a solution's saved times.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from aquakin.plant.dosing import dose_flow_at
from aquakin.plant.flow_setpoint import influent_stream
from aquakin.plant.unit_sweep import unit_sweep
from aquakin.plant.units import (
    GasExportUnit,
    OxygenTransferUnit,
    ReactionBalanceUnit,
    ReagentDosingUnit,
)


class BoundaryTerms(NamedTuple):
    """The balance's flux terms at one instant (or, over saved times, each with
    a leading ``n_t`` axis).

    Every term is per the plant's time unit and in each model's own units; the
    balance weighs them by their components' content.

    Attributes
    ----------
    influents : dict
        ``{influent: (Q, C)}``, each influent's flow and concentrations.
    doses : dict
        ``{dosing unit: Q}``, each :class:`~aquakin.plant.units.ReagentDosingUnit`'s
        dose flow (its reagent's composition is fixed).
    outlets : dict
        ``{(unit, port): (Q, C)}``, every unit output stream.
    reactions : dict
        ``{unit: (reaction, volumes)}`` for each
        :class:`~aquakin.plant.units.ReactionBalanceUnit`: its reaction term per
        volume and the volume each species' term acts on.
    transfers : dict
        ``{unit: (oxygen, stripped)}`` for each reactive
        :class:`~aquakin.plant.units.OxygenTransferUnit`: its aeration transfer
        per volume, on the aerated oxygen and on the co-stripped gases.
    gas_exports : dict
        ``{unit: vented}`` for each :class:`~aquakin.plant.units.GasExportUnit`:
        what it vents through its own gas phase.
    """

    influents: dict
    doses: dict
    outlets: dict
    reactions: dict
    transfers: dict
    gas_exports: dict


def reactive_units(plant) -> list[str]:
    """The units whose reaction term the balance integrates, in plant order."""
    return [n for n in plant._unit_order if isinstance(plant.units[n], ReactionBalanceUnit)]


def boundary_terms_at(plant, t, state_full, params_full, maps=(None, None)) -> BoundaryTerms:
    """The balance's flux terms at one instant, from one sweep of the plant.

    Parameters
    ----------
    plant : Plant
        The plant, with its state and parameter layouts built.
    t : jnp.ndarray
        Time (the plant's native unit).
    state_full : jnp.ndarray
        The flat plant state at ``t``.
    params_full : jnp.ndarray
        The full plant parameter vector.
    maps : tuple, optional
        The cached ``(recycle_map, flow_map)``
        (``RecycleResolver.cached_maps``), or ``(None, None)`` to probe them.

    Returns
    -------
    BoundaryTerms
    """
    states = plant._split_state(state_full)
    recycle_map, flow_map = maps
    sweep = unit_sweep(plant, t, states, params_full, None, recycle_map, flow_map)
    unit_params = {name: plant._params_for_unit(name, params_full) for name in plant.units}

    influents = {}
    for name in plant.influents:
        stream = influent_stream(plant, name, t, params_full, None)
        influents[name] = (stream.Q, stream.C)
    doses = {
        name: dose_flow_at(unit, sweep.signals.get(name), unit_params[name])
        for name, unit in plant.units.items()
        if isinstance(unit, ReagentDosingUnit)
    }
    outlets = {key: (stream.Q, stream.C) for key, stream in sweep.outputs.items()}

    reactions, transfers = {}, {}
    for name in reactive_units(plant):
        unit = plant.units[name]
        args = (states[name], sweep.inputs[name], unit_params[name], sweep.signals[name])
        reactions[name] = (
            unit.reaction_term(*args),
            unit.reaction_volumes(states[name], unit_params[name]),
        )
        if isinstance(unit, OxygenTransferUnit):
            transfers[name] = unit.oxygen_transfer(
                t, states[name], sweep.inputs[name], unit_params[name], sweep.signals[name]
            )
    gas_exports = {
        name: plant.units[name].gas_export(states[name], params=unit_params[name])
        for name in plant._state_layout
        if isinstance(plant.units[name], GasExportUnit)
    }
    return BoundaryTerms(influents, doses, outlets, reactions, transfers, gas_exports)


def boundary_terms(plant, solution, params) -> BoundaryTerms:
    """:func:`boundary_terms_at` at every saved time of ``solution``, batched by
    one :func:`jax.vmap`, each term with a leading ``n_t`` axis.

    Parameters
    ----------
    plant : Plant
        The solved plant, with its layouts built.
    solution : PlantSolution
        The saved trajectory (its native times and states are read).
    params : jnp.ndarray
        The plant parameter vector the solve used.

    Returns
    -------
    BoundaryTerms
    """
    params_full = plant._coerce_params(params)
    ts = jnp.asarray(solution.t_native)
    states_flat = jnp.asarray(solution.state)
    maps = plant._recycle.cached_maps(ts[0], plant._split_state(states_flat[0]), params_full)
    return jax.vmap(lambda t_i, row: boundary_terms_at(plant, t_i, row, params_full, maps))(
        ts, states_flat
    )
