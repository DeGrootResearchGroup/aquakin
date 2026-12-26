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

from aquakin.plant.performance import source_unit
from aquakin.plant.saved.saving import state_positions
from aquakin.plant.saved.writer import saved_streams
from aquakin.study.common import (
    FINAL_STATE_FILE,
    MEASURED_FILE,
    PARAMETERS_FILE,
    STATES_DIR,
    STREAMS_FILE,
    StudyError,
)
from aquakin.study.influents import StudyPlant
from aquakin.utils.result_files import read_named_values, read_trajectory


def saved_solution(plant, out: Path, time_unit: str | None, what: str, purpose: str):
    """A simulation in time's solution and parameters.

    Parameters
    ----------
    plant : Plant
        The plant it ran, built from its flowsheet.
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
    solution : PlantSolution
    params : jax.Array
        The full parameter vector it ran with.

    Raises
    ------
    StudyError
        If a unit's state was not saved.
    """
    import jax.numpy as jnp

    from aquakin.plant.results import PlantSolution

    params = plant.parameter_values(read_named_values(out / PARAMETERS_FILE))
    times, states = _saved_states(plant, out, what, purpose)
    solution = PlantSolution(
        t=jnp.asarray(times),
        state=jnp.asarray(states),
        plant=plant,
        _requested_time_unit=time_unit,
        params=params,
    )
    return solution, params


def saved_states_complete(plant, out: Path) -> bool:
    """Whether a run in time saved the state of every unit that has one, as
    :func:`saved_solution` needs."""
    return all((out / STATES_DIR / f"{u}.csv").is_file() for u in state_positions(plant))


def saved_stream_series(plant, out: Path, streams, boundaries: bool, time_unit: str | None):
    """A simulation in time's saved times, the streams it saved whole and its
    parameters, from ``streams.csv``.

    What a run that did not save every unit's state still gives: the streams
    it named and, with ``boundaries``, the plant's outlets.

    Parameters
    ----------
    plant : Plant
        The plant it ran, built from its flowsheet.
    out : pathlib.Path
        Its results folder.
    streams : sequence of str
        The streams the simulation saved (its ``streams:``).
    boundaries : bool
        Whether it saved the plant's outlets too.
    time_unit : str or None
        The time unit its times are in (the study's ``time_unit``), which each
        stream reports; ``None`` for the plant's.

    Returns
    -------
    t : numpy.ndarray
    series : dict
        ``{name: StreamSeries}`` of each stream saved.
    params : jax.Array
    """
    import jax.numpy as jnp

    from aquakin.plant.streams import StreamSeries

    params = plant.parameter_values(read_named_values(out / PARAMETERS_FILE))
    names = saved_streams(plant, streams, boundaries)
    t, columns = read_trajectory(out / STREAMS_FILE) if names else (np.zeros(0), {})
    series = {}
    for name in names:
        model = plant.units[source_unit(plant, name)].model
        C = np.column_stack([columns[f"{name}.{sp}"] for sp in model.species])
        T = columns.get(f"{name}.T")
        series[name] = StreamSeries(
            t=jnp.asarray(t),
            Q=jnp.asarray(columns[f"{name}.Q"]),
            C=jnp.asarray(C),
            model=model,
            T=None if T is None else jnp.asarray(T),
            _requested_time_unit=time_unit or plant.time_unit,
            _flow_time_unit=plant.time_unit,
        )
    return t, series, params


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
    times = next(iter(tables.values()))[0] if tables else _series_times(out, what, purpose)
    states = np.tile(np.asarray(plant.initial_state(), dtype=float), (times.size, 1))
    for unit, entries in positions.items():
        columns = tables[unit][1]
        for name, i in entries.items():
            states[:, i] = columns[f"{unit}.{name}"]
    return times, states


def _series_times(out: Path, what: str, purpose: str) -> np.ndarray:
    """The saved times of a run whose plant has no unit with a state (only
    stateless units, so no ``states/`` file), from the streams or measurements
    it saved over time.

    Raises
    ------
    StudyError
        If the run saved neither.
    """
    for name in (STREAMS_FILE, MEASURED_FILE):
        if (out / name).is_file():
            return read_trajectory(out / name)[0]
    raise StudyError(
        f"{what}: {purpose} at the times the run saved, and this plant has no unit "
        "with a state, so they are read from its streams or measurements, which this "
        "run did not save; run it with boundaries: true"
    )


def saved_steady_state(target: StudyPlant, out: Path):
    """The plant a steady-state simulation ran, its state as a solution of one
    time (``t = 0``) and its parameters, from ``final_state.yaml``.

    Parameters
    ----------
    target : StudyPlant
        The plant it ran: its flowsheet and any influent tables.
    out : pathlib.Path
        Its results folder.

    Returns
    -------
    plant : Plant
    solution : PlantSolution
    params : jax.Array
    """
    import jax.numpy as jnp

    from aquakin.plant.results import PlantSolution

    plant = target.build()
    params = plant.parameter_values(read_named_values(out / PARAMETERS_FILE))
    saved = read_named_values(out / FINAL_STATE_FILE)
    state = np.array(plant.initial_state(), dtype=float)
    for unit, entries in state_positions(plant).items():
        for name, i in entries.items():
            state[i] = saved[unit][name]
    solution = PlantSolution(
        t=jnp.zeros(1), state=jnp.asarray(state)[None, :], plant=plant, params=params
    )
    return plant, solution, params
