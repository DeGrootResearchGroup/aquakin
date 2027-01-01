"""What a simulation saves beyond the streams it names: each unit's state over
time and the plant's boundaries (the influents that enter it and the streams
that leave it).

A run in time keeps every unit's state (``states/<unit>.csv``, one file per
unit, its columns ``<unit>.<state name>``) unless the study's ``states`` says
otherwise, so nothing the solve computed is lost; and its boundaries, the flows
a plant is judged by, as series of their own. The same outlet rule names the
streams of the editor's plain simulation (:func:`~aquakin.study.simulation_study`).
"""

from __future__ import annotations

import numpy as np

from aquakin.plant.saved.common import ResultsError


def plant_outlets(plant) -> list[str]:
    """The streams that leave the plant: each output port whose stream no unit
    takes (every output port carries material: a unit that only publishes a signal
    has none), by its stream name when it has one, in plant order.

    Parameters
    ----------
    plant : Plant

    Returns
    -------
    list of str
    """
    named = {endpoint: name for name, endpoint in plant.list_streams().items()}
    dangling = set(plant.check().dangling_outputs)
    return [named.get(p, p) for p in plant.list_ports() if p in dangling]


def state_positions(plant) -> dict[str, dict[str, int]]:
    """``{unit: {state name: index in the plant's state vector}}``, read through
    :meth:`~aquakin.plant.Plant.named_state` so the names are those a stored
    state uses."""
    size = int(np.asarray(plant.initial_state()).shape[0])
    named = plant.named_state(np.arange(size, dtype=float))
    return {unit: {n: int(i) for n, i in states.items()} for unit, states in named.items()}


def saved_units(plant, states) -> list[str]:
    """The units whose state a run saves: every unit with a state for
    ``"all"``, none for ``"none"``, else those named (each checked).

    Raises
    ------
    ResultsError
        If a named unit has no state, or is not in the plant.
    """
    positions = state_positions(plant)
    if states == "all":
        return list(positions)
    if states == "none":
        return []
    unknown = [u for u in states if u not in positions]
    if unknown:
        raise ResultsError(
            f"states: {unknown} are not units with a state; the units with one are "
            f"{list(positions)}"
        )
    return list(states)


def state_columns(plant, state, units: list[str]) -> dict[str, dict[str, np.ndarray]]:
    """Each unit's states over time, ``{unit: {"<unit>.<name>": values}}``.

    Parameters
    ----------
    plant : Plant
    state : array-like
        The solution's states, shape ``(n_t, n_states)``.
    units : list of str
        The units to give.
    """
    values = np.asarray(state, dtype=float)
    positions = state_positions(plant)
    return {
        unit: {f"{unit}.{name}": values[:, i] for name, i in positions[unit].items()}
        for unit in units
    }


def influent_columns(
    plant, t_native, params=None, design: dict | None = None
) -> dict[str, np.ndarray]:
    """Each influent over time, ``{"<influent>.<Q|T|species>": values}``.

    Parameters
    ----------
    plant : Plant
    t_native : array-like
        The saved times on the plant's clock, shape ``(n_t,)``.
    params : array-like, optional
        The plant's parameters, which an influent's named constants and its
        temperature offset are read from; its defaults when ``None``.
    design : dict, optional
        The influent override the solution was solved under (its ``_design``).
    """
    from aquakin.plant.flow_setpoint import plant_influent_over_times

    t = np.asarray(t_native, dtype=float)
    columns: dict[str, np.ndarray] = {}
    for name, feed in plant.influents.items():
        Q, C, T = plant_influent_over_times(plant, name, t, params, design)
        columns[f"{name}.Q"] = np.asarray(Q, dtype=float)
        if T is not None:
            columns[f"{name}.T"] = np.asarray(T, dtype=float)
        for i, species in enumerate(feed.model.species):
            columns[f"{name}.{species}"] = np.asarray(C, dtype=float)[:, i]
    return columns
