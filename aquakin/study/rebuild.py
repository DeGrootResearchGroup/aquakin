"""A simulation study's run rebuilt from what it saved: the plant it ran, its
parameters and the plant's whole state at every saved time.

What a run did not save as a table is computed again from this, through the
plant's own functions: a stream (``read_results``'s ``"stream:<name>"``) and
the run's mass balance (:func:`~aquakin.study.study_mass_balance`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from aquakin.plant.saved.saving import state_positions
from aquakin.study.common import PARAMETERS_FILE, RESULTS, STATES_DIR, StudyError
from aquakin.study.study import _flowsheet, check_study
from aquakin.utils.result_files import read_named_values, read_trajectory

if TYPE_CHECKING:  # pragma: no cover
    import jax

    from aquakin.plant import Plant
    from aquakin.plant.results import PlantSolution

__all__ = ["SavedRun", "rebuild_run"]


@dataclass
class SavedRun:
    """A simulation study's run, rebuilt from its saved unit states.

    Attributes
    ----------
    flowsheet : pathlib.Path
        The flowsheet file the study ran (its snapshot when frozen).
    plant : Plant
        The plant built from it.
    solution : PlantSolution
        The plant's state at every saved time.
    params : jax.Array
        The plant parameters the run used.
    time_unit : str
        The unit of the saved times (the study's, else the plant's).
    """

    flowsheet: Path
    plant: Plant
    solution: PlantSolution
    params: jax.Array
    time_unit: str


def rebuild_run(folder: Path, study, what: str, purpose: str, again: str) -> SavedRun:
    """The run of the simulation study in ``folder``, rebuilt from the unit
    states it saved.

    Parameters
    ----------
    folder : pathlib.Path
        The study folder.
    study : Study
        Its study, as :func:`~aquakin.study.load_study` reads it.
    what : str
        What is asked for, opening each error message (``"stream:effluent"``).
    purpose : str
        What the rebuild is for, as the messages say it (``"a stream is
        rebuilt"``).
    again : str
        What running the study again gives, in the stale-study message
        (``"rebuild its streams"``).

    Returns
    -------
    SavedRun

    Raises
    ------
    StudyError
        Unless the study is a simulation in time that saved every unit's state
        and is fresh (a frozen study runs its snapshot, so it stays fresh).
    """
    import jax.numpy as jnp

    from aquakin.plant import Plant
    from aquakin.plant.results import PlantSolution

    if study.kind != "simulate" or study.time is None:
        raise StudyError(
            f"{what}: {purpose} from every unit's state over time, which only "
            f"a simulation in time saves"
        )
    status = check_study(folder)
    if status.state != "fresh":
        why = "; ".join(status.reasons) or status.state
        raise StudyError(
            f"{what}: study {folder.name} is {status.state} ({why}), so its plant is no "
            f"longer the one that ran; run it again to {again}"
        )
    flowsheet = _flowsheet(folder, study)
    plant = Plant.from_spec(flowsheet)
    out = folder / RESULTS
    params = plant.parameter_values(read_named_values(out / PARAMETERS_FILE))
    times, states = _saved_states(plant, out, what, purpose)
    solution = PlantSolution(
        t=jnp.asarray(times),
        state=jnp.asarray(states),
        plant=plant,
        _requested_time_unit=study.time.time_unit,
    )
    return SavedRun(
        flowsheet=flowsheet,
        plant=plant,
        solution=solution,
        params=params,
        time_unit=study.time.time_unit or plant.time_unit,
    )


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
