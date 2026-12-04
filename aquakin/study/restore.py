"""A simulation's plant and solution, restored from the results it saved.

A simulate study saves each unit's state (``states/<unit>.csv``, or
``final_state.yaml`` at steady state) and the parameters it ran with, not the
solution object. What reads its results beyond the tables it wrote rebuilds the
plant from the study's flowsheet and the solution from those states, and then
asks the plant as the run would have: a stream it did not save and its mass
balance (through :func:`~aquakin.study.rebuild.rebuild_run`, which first checks
the study), and an evaluation of the plant (:mod:`aquakin.study.evaluation`).

These functions read a results folder and check nothing about the study, so
they sit below ``study.py``, which runs the evaluation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from aquakin.plant.saved.saving import state_positions
from aquakin.study.common import FINAL_STATE_FILE, PARAMETERS_FILE, STATES_DIR, StudyError
from aquakin.utils.result_files import read_named_values, read_trajectory


def saved_solution(flowsheet: Path, out: Path, time_unit: str | None, what: str, purpose: str):
    """The plant a simulation in time ran, its solution and its parameters.

    Parameters
    ----------
    flowsheet : pathlib.Path
        The spec the simulation built its plant from.
    out : pathlib.Path
        Its results folder.
    time_unit : str or None
        The time unit its times are in (the study's ``time_unit``).
    what : str
        What is asked for, opening the error message (``"stream:effluent"``).
    purpose : str
        What the rebuild is for, as the message says it (``"a stream is
        rebuilt"``).

    Returns
    -------
    plant : Plant
    solution : PlantSolution
    params : jax.Array
        The full parameter vector it ran with.

    Raises
    ------
    StudyError
        If a unit's state was not saved.
    """
    import jax.numpy as jnp

    from aquakin.plant import Plant
    from aquakin.plant.results import PlantSolution

    plant = Plant.from_spec(flowsheet)
    params = plant.parameter_values(read_named_values(out / PARAMETERS_FILE))
    times, states = _saved_states(plant, out, what, purpose)
    solution = PlantSolution(
        t=jnp.asarray(times),
        state=jnp.asarray(states),
        plant=plant,
        _requested_time_unit=time_unit,
    )
    return plant, solution, params


def _saved_states(plant, out: Path, what: str, purpose: str) -> tuple[np.ndarray, np.ndarray]:
    """The saved times and the plant's whole state at each, from
    ``states/<unit>.csv`` (one file per unit with a state).

    Raises
    ------
    StudyError
        If a unit's state was not saved.
    """
    positions = state_positions(plant)
    missing = [u for u in positions if not (out / STATES_DIR / f"{u}.csv").is_file()]
    if missing:
        raise StudyError(
            f"{what}: {purpose} from every unit's state, and this run did not "
            f"save {missing}'s; run it with states: all"
        )
    tables = {u: read_trajectory(out / STATES_DIR / f"{u}.csv") for u in positions}
    times = next(iter(tables.values()))[0] if tables else np.zeros(0)
    states = np.tile(np.asarray(plant.initial_state(), dtype=float), (times.size, 1))
    for unit, entries in positions.items():
        columns = tables[unit][1]
        for name, i in entries.items():
            states[:, i] = columns[f"{unit}.{name}"]
    return times, states


def saved_steady_state(flowsheet: Path, out: Path):
    """The plant a steady-state simulation ran, its state as a solution of one
    time (``t = 0``) and its parameters, from ``final_state.yaml``.

    Parameters
    ----------
    flowsheet : pathlib.Path
        The spec the simulation built its plant from.
    out : pathlib.Path
        Its results folder.

    Returns
    -------
    plant : Plant
    solution : PlantSolution
    params : jax.Array
    """
    import jax.numpy as jnp

    from aquakin.plant import Plant
    from aquakin.plant.results import PlantSolution

    plant = Plant.from_spec(flowsheet)
    params = plant.parameter_values(read_named_values(out / PARAMETERS_FILE))
    saved = read_named_values(out / FINAL_STATE_FILE)
    state = np.array(plant.initial_state(), dtype=float)
    for unit, entries in state_positions(plant).items():
        for name, i in entries.items():
            state[i] = saved[unit][name]
    solution = PlantSolution(t=jnp.zeros(1), state=jnp.asarray(state)[None, :], plant=plant)
    return plant, solution, params
