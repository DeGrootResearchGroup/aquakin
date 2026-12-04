"""An ``evaluate`` study: a simulate study's results judged as a plant is.

It reads the simulation's saved results, rebuilds its plant and solution
(:mod:`aquakin.study.restore`), and evaluates them with
:func:`~aquakin.plant.performance.evaluate_plant`: the effluent's averages and
loads, the energy, the sludge, the benchmark indices when asked for, the cost
and carbon with their factors, and each limit. Changing a limit or a price
reruns only the evaluation, never the simulation.

Results, in ``results/``: ``evaluation.yaml`` (every figure with its unit, what
was left out and why, and whether every limit was met) and ``compliance.csv``
(one row per limit).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, field_validator

from aquakin.study.common import (
    _STRICT,
    COMPLIANCE_FILE,
    EVALUATION_FILE,
    RESULTS,
    StudyError,
    _to_float,
)
from aquakin.study.restore import saved_solution, saved_steady_state
from aquakin.utils.result_files import write_table, write_yaml

#: The statistics a limit of a steady state can state: a steady state has one
#: value per channel, so a percentile or a fraction of time says nothing.
STEADY_BASES = ("mean", "max", "load")


class _Limit(BaseModel):
    """A limit of ``study.yaml``: a :class:`~aquakin.plant.performance.Limit`."""

    model_config = _STRICT
    stream: str
    channel: str
    max: float
    basis: str = "mean"  # one of BASES, checked by Limit
    period: float | None = None
    q: float | None = None
    allowed: float = 0.0

    _floats = field_validator("max", "period", "q", "allowed", mode="before")(_to_float)


class _Costs(BaseModel):
    """The prices of ``study.yaml``'s ``costs:``, each defaulting to
    :class:`~aquakin.plant.cost.CostFactors`'s."""

    model_config = _STRICT
    currency: str | None = None
    energy_price: float | None = None
    carbon_price: float | None = None
    sludge_disposal_price: float | None = None
    biogas_value: float | None = None
    ghg_price: float | None = None
    capex_annual: float | None = None

    _floats = field_validator(
        "energy_price",
        "carbon_price",
        "sludge_disposal_price",
        "biogas_value",
        "ghg_price",
        "capex_annual",
        mode="before",
    )(_to_float)


def limits_of(study) -> tuple:
    """The study's limits as :class:`~aquakin.plant.performance.Limit` records.

    Raises
    ------
    ValueError
        If a limit is not one :class:`~aquakin.plant.performance.Limit` takes.
    """
    from aquakin.plant.performance import Limit

    return tuple(Limit(**limit.model_dump()) for limit in study.limits)


def evaluation_settings(study, steady: bool):
    """The :class:`~aquakin.plant.performance.EvaluationSettings` of an
    evaluate study, for a simulation in time or at steady state.

    Raises
    ------
    StudyError
        If a steady state is given a window, or a limit it cannot state.
    """
    from aquakin.plant.cost import CostFactors
    from aquakin.plant.performance import DEFAULT_CHANNELS, EvaluationSettings

    if steady:
        if study.window is not None:
            raise StudyError(
                f"window: the simulation {study.simulation!r} is a steady state, one time "
                f"with no start-up to leave out; remove the window"
            )
        refused = [f"{x.channel} ({x.basis})" for x in study.limits if x.basis not in STEADY_BASES]
        if refused:
            raise StudyError(
                f"limits: the simulation {study.simulation!r} is a steady state, with one "
                f"value per channel, so a limit states its {' or '.join(STEADY_BASES)}, "
                f"not {refused}; simulate the plant in time for these"
            )
    costs = study.costs
    return EvaluationSettings(
        channels=tuple(study.channels) if study.channels else DEFAULT_CHANNELS,
        limits=limits_of(study),
        window=study.window,
        indices=study.indices,
        cost_factors=None if costs is None else CostFactors(**costs.model_dump(exclude_none=True)),
        grid_factor=study.grid_factor,
    )


def run_evaluation(simulation: Path, flowsheet: Path, sim_study, study, out: Path, progress):
    """Evaluate a simulate study's results and write the evaluation's files.

    Parameters
    ----------
    simulation : pathlib.Path
        The simulate study's folder (its frozen copy when the evaluation is
        frozen), whose results are fresh.
    flowsheet : pathlib.Path
        The spec it built its plant from.
    sim_study, study
        The simulate study's settings and the evaluate study's.
    out : pathlib.Path
        Where to write.
    progress : callable or None
        See :mod:`aquakin.progress`.

    Returns
    -------
    list of pathlib.Path
        The files written.

    Raises
    ------
    StudyError
        If the simulation did not save every unit's state, or the evaluation
        is refused (a window with no saved time, a channel or limit its streams
        cannot give, a limit on a stream the plant does not have).
    """
    from aquakin.plant.performance import evaluate_plant
    from aquakin.progress import report

    steady = sim_study.time is None
    settings = evaluation_settings(study, steady)
    report(progress, "setup", 0, None, "rebuilding the simulation's plant")
    if steady:
        plant, solution, params = saved_steady_state(flowsheet, simulation / RESULTS)
    else:
        what = f"simulation {study.simulation!r}"
        time_unit = sim_study.time.time_unit
        plant, solution, params = saved_solution(
            flowsheet, simulation / RESULTS, time_unit, what, "it is rebuilt"
        )
    report(progress, "evaluate", 0, 1, "evaluating the plant")
    try:
        evaluation = evaluate_plant(plant, solution, params, settings)
    except (ValueError, KeyError) as exc:
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        raise StudyError(f"the evaluation of {study.simulation!r}: {message}") from exc
    report(progress, "evaluate", 1, 1, "writing the results")
    return write_evaluation(out, evaluation)


def write_evaluation(out: Path, evaluation) -> list[Path]:
    """Write ``evaluation.yaml`` (every figure but the limits, and whether all
    were met) and, when there are limits, ``compliance.csv`` (one row each).

    Parameters
    ----------
    out : pathlib.Path
    evaluation : PlantEvaluation

    Returns
    -------
    list of pathlib.Path
    """
    data = _plain(evaluation.as_dict())
    rows = data.pop("compliance")
    written = [write_yaml(out / EVALUATION_FILE, data)]
    if rows:
        columns = {name: [_cell(row[name]) for row in rows] for name in rows[0]}
        written.append(write_table(out / COMPLIANCE_FILE, columns))
    return written


def _plain(value: Any) -> Any:
    """``value`` with numbers as ``float`` and tuples as lists, as YAML writes them."""
    if isinstance(value, dict):
        return {key: _plain(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (bool, str)) or value is None:
        return value
    return float(value)


def _cell(value):
    """A cell of ``compliance.csv``: a pass as ``true`` / ``false``, as YAML writes it."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value
