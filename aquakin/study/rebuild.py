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

from aquakin.study.common import RESULTS, StudyError
from aquakin.study.restore import saved_solution
from aquakin.study.scenarios import scenario_plant, scenario_results
from aquakin.study.simulate import study_plant
from aquakin.study.study import check_study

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


def rebuild_run(
    folder: Path, study, what: str, purpose: str, again: str, scenario: str | None = None
) -> SavedRun:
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
    scenario : str, optional
        For a scenarios study, the scenario whose run is rebuilt.

    Returns
    -------
    SavedRun

    Raises
    ------
    StudyError
        Unless the study is a simulation in time (or a scenario of scenarios run
        in time) that saved every unit's state and is fresh (a frozen study runs
        its snapshot, so it stays fresh).
    """
    if study.kind == "scenarios" and scenario is None:
        raise StudyError(f"{what}: name the scenario whose run is read (scenario=)")
    kind = "scenarios" if scenario is not None else "simulate"
    if study.kind != kind or study.time is None:
        raise StudyError(
            f"{what}: {purpose} from every unit's state over time, which only "
            f"a simulation in time saves"
            + ("" if scenario is None else ", or a scenario of a scenarios study run in time")
        )
    status = check_study(folder)
    if status.state != "fresh":
        why = "; ".join(status.reasons) or status.state
        raise StudyError(
            f"{what}: study {folder.name} is {status.state} ({why}), so its plant is no "
            f"longer the one that ran; run it again to {again}"
        )
    target = (
        study_plant(folder, study) if scenario is None else scenario_plant(folder, study, scenario)
    )
    plant = target.build()
    out = folder / RESULTS if scenario is None else scenario_results(folder / RESULTS, scenario)
    solution, params = saved_solution(plant, out, study.time.time_unit, what, purpose)
    return SavedRun(
        flowsheet=target.flowsheet,
        plant=plant,
        solution=solution,
        params=params,
        time_unit=study.time.time_unit or plant.time_unit,
    )
