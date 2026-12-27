"""An ``evaluate`` study: a simulate study's results judged as a plant is.

It reads the simulation's saved results, rebuilds its plant and solution
(:mod:`aquakin.study.restore`), and evaluates them with
:func:`~aquakin.plant.performance.evaluate_plant`: the effluent's averages and
loads, the energy, the sludge, the benchmark indices when asked for, the cost
and carbon with their factors, and each limit. Changing a limit or a price
reruns only the evaluation, never the simulation.

A simulation that did not save every unit's state is evaluated from the
streams it saved (:func:`~aquakin.plant.performance.evaluate_streams`): the
effluent and the limits, with a note that the energy and sludge need the
states.

Results, in ``results/``: ``evaluation.yaml`` (every figure with its unit, what
was left out and why, and whether every limit was met) and ``compliance.csv``
(one row per limit).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, field_validator

from aquakin.study.common import (
    _STRICT,
    COMPLIANCE_FILE,
    EVALUATION_FILE,
    NO_DISCHARGE,
    RESULTS,
    StudyError,
    _to_float,
)
from aquakin.study.influents import StudyPlant
from aquakin.study.restore import (
    saved_solution,
    saved_states_complete,
    saved_steady_state,
    saved_stream_series,
)
from aquakin.utils.result_files import write_table, write_yaml

# The note of an evaluation from saved streams: what to rerun for the rest.
_STREAMS_ONLY = (
    "the simulation {name!r} did not save every unit's state, so only its streams "
    "were evaluated; run it with states: all for the energy and sludge"
)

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


class _AerationSystem(BaseModel):
    """The diffuser and blower design of ``study.yaml``'s ``aeration_system:``:
    an :class:`~aquakin.plant.aeration_system.AerationSystem`, each setting
    but the depth defaulting to its."""

    model_config = _STRICT
    depth: float
    sote: float | None = None
    sote_per_meter: float | None = None
    fouling_F: float | None = None
    standard_do_sat: float | None = None
    o2_per_air: float | None = None
    blower_efficiency: float | None = None
    headloss_kpa: float | None = None
    p_atm_kpa: float | None = None
    gamma: float | None = None

    _floats = field_validator(
        "depth",
        "sote",
        "sote_per_meter",
        "fouling_F",
        "standard_do_sat",
        "o2_per_air",
        "blower_efficiency",
        "headloss_kpa",
        "p_atm_kpa",
        "gamma",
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


def aeration_system_of(study):
    """The study's :class:`~aquakin.plant.aeration_system.AerationSystem`, or
    ``None`` without one.

    Raises
    ------
    ValueError
        If the design is not one ``AerationSystem`` takes.
    """
    from aquakin.plant.aeration_system import AerationSystem

    system = study.aeration_system
    return None if system is None else AerationSystem(**system.model_dump(exclude_none=True))


def evaluation_settings(study, steady: bool, subject: str | None = None):
    """The :class:`~aquakin.plant.performance.EvaluationSettings` of an
    evaluate study (or a scenarios study), for a simulation in time or at
    steady state.

    ``subject`` names what is evaluated, with its verb, in the messages
    (default: ``"the simulation '<name>' is"``, the one the evaluate study
    names).

    Raises
    ------
    StudyError
        If a steady state is given a window, or a limit it cannot state.
    ValueError
        If the aeration system is not one
        :class:`~aquakin.plant.aeration_system.AerationSystem` takes (a study
        refuses it when read, :func:`aeration_system_of`).
    """
    from aquakin.plant.cost import CostFactors
    from aquakin.plant.performance import DEFAULT_CHANNELS, EvaluationSettings

    subject = subject or f"the simulation {study.simulation!r} is"
    if steady:
        if study.window is not None:
            raise StudyError(
                f"window: {subject} a steady state, one time with no start-up to leave "
                f"out; remove the window"
            )
        refused = [f"{x.channel} ({x.basis})" for x in study.limits if x.basis not in STEADY_BASES]
        if refused:
            raise StudyError(
                f"limits: {subject} a steady state, with one value per channel, so a "
                f"limit states its {' or '.join(STEADY_BASES)}, not {refused}; simulate "
                f"the plant in time for these"
            )
    costs = study.costs
    # The settings left unset keep EvaluationSettings' defaults.
    given = {
        name: getattr(study, name)
        for name in ("do_saturation", "digester_feed_T_C", "digester_T_C")
        if getattr(study, name) is not None
    }
    return EvaluationSettings(
        channels=tuple(study.channels) if study.channels else DEFAULT_CHANNELS,
        limits=limits_of(study),
        window=study.window,
        indices=study.indices,
        cost_factors=None if costs is None else CostFactors(**costs.model_dump(exclude_none=True)),
        grid_factor=study.grid_factor,
        aeration_system=aeration_system_of(study),
        **given,
    )


def run_evaluation(simulation: Path, target: StudyPlant, sim_study, study, out: Path, progress):
    """Evaluate a simulate study's results and write the evaluation's files.

    Parameters
    ----------
    simulation : pathlib.Path
        The simulate study's folder (its frozen copy when the evaluation is
        frozen), whose results are fresh.
    target : StudyPlant
        The plant it ran: its flowsheet and any influent tables.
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
        If the evaluation is refused (a window with no saved time, a channel or
        limit its streams cannot give, a limit on a stream the plant does not
        have or, without every unit's state, one the simulation did not save).
    """
    from aquakin.progress import report

    steady = sim_study.time is None
    settings = evaluation_settings(study, steady)
    report(progress, "setup", 0, None, "rebuilding the simulation's plant")
    try:
        evaluate = evaluator(simulation / RESULTS, target, sim_study, study.simulation, settings)
        report(progress, "evaluate", 0, 1, "evaluating the plant")
        evaluation = evaluate()
    except (ValueError, KeyError) as exc:
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        raise StudyError(f"the evaluation of {study.simulation!r}: {message}") from exc
    report(progress, "evaluate", 1, 1, "writing the results")
    return write_evaluation(out, evaluation)


def evaluator(results: Path, target: StudyPlant, sim_study, name: str | None, settings):
    """The evaluation of a simulation's results, ready to run.

    Parameters
    ----------
    results : pathlib.Path
        The simulation's results folder (a simulate study's, or one run of a
        scenarios study).
    target : StudyPlant
        The plant it ran: its flowsheet and any influent tables.
    sim_study
        Its settings (``time``, ``streams``, ``boundaries``).
    name : str or None
        Its name, for the messages.
    settings : EvaluationSettings

    Returns
    -------
    callable
        ``() -> PlantEvaluation``.
    """
    from aquakin.plant.performance import evaluate_plant

    if sim_study.time is None:
        plant, solution, params = saved_steady_state(target, results)
        return lambda: evaluate_plant(plant, solution, params, settings)
    saved = saved_simulation(target, results, sim_study, name, "it is rebuilt")
    return lambda: saved.evaluate(settings)


@dataclass(frozen=True)
class SavedSimulation:
    """A simulation in time's saved results, as an evaluation reads them.

    With every unit's state, its plant and solution rebuilt (``solution``),
    which :func:`~aquakin.plant.performance.evaluate_plant` reads; otherwise
    the streams it saved (``t``, ``streams``), which
    :func:`~aquakin.plant.performance.evaluate_streams` reads. The evaluation
    and its charts both read it, so they read the same figures.
    """

    name: str | None
    plant: Any
    params: Any
    time_unit: str | None
    solution: Any = None
    t: Any = None
    streams: dict | None = None

    def evaluate(self, settings):
        """The evaluation, with a note when it had only the streams."""
        from aquakin.plant.performance import evaluate_plant, evaluate_streams

        if self.solution is not None:
            return evaluate_plant(self.plant, self.solution, self.params, settings)
        streams = self.streams or {}
        self._refuse_unsaved(settings, streams)
        ev = evaluate_streams(self.plant, self.t, streams, self.params, settings, self.time_unit)
        ev.notes.append(_STREAMS_ONLY.format(name=self.name))
        return ev

    def _refuse_unsaved(self, settings, streams: dict) -> None:
        """Refuse a limit on a stream the simulation did not save, saying how
        to save it."""
        from aquakin.plant.performance import stream_lookup

        stream_of = stream_lookup(self.plant, streams)
        for limit in settings.limits:
            try:
                stream_of(limit.stream)
            except KeyError:
                raise StudyError(
                    f"limit on {limit.stream}.{limit.channel}: the simulation {self.name!r} "
                    f"did not save the stream {limit.stream!r} or every unit's state; add "
                    f"{limit.stream} to its streams, or run it with states: all"
                ) from None

    def limit_inputs(self, limit, window) -> tuple:
        """What :func:`~aquakin.plant.performance.check_limit` is given for
        ``limit``, as :meth:`evaluate` checks it."""
        from aquakin.plant.performance import limit_inputs, streams_limit_inputs

        if self.solution is not None:
            return limit_inputs(self.plant, self.solution, self.params, limit, window)
        streams = self.streams or {}
        return streams_limit_inputs(
            self.plant, self.t, streams, self.params, limit, window, self.time_unit
        )


def saved_simulation(target: StudyPlant, results: Path, sim_study, name: str | None, purpose: str):
    """A simulate study's results in time, read as an evaluation reads them.

    Parameters
    ----------
    target : StudyPlant
        The plant it ran: its flowsheet and any influent tables.
    results : pathlib.Path
        Its results folder.
    sim_study
        Its settings (``time``, ``streams``, ``boundaries``).
    name : str or None
        Its name, for the messages.
    purpose : str
        What it is read for, as a message says it.

    Returns
    -------
    SavedSimulation
    """
    plant = target.build()
    time_unit = sim_study.time.time_unit
    if saved_states_complete(plant, results):
        what = f"simulation {name!r}"
        solution, params = saved_solution(plant, results, time_unit, what, purpose)
        return SavedSimulation(name, plant, params, time_unit, solution=solution)
    t, streams, params = saved_stream_series(
        plant, results, sim_study.streams, sim_study.boundaries, time_unit
    )
    return SavedSimulation(name, plant, params, time_unit, t=t, streams=streams)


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
        columns = {
            name: [(_passed_cell if name == "passed" else _cell)(row[name]) for row in rows]
            for name in rows[0]
        }
        written.append(write_table(out / COMPLIANCE_FILE, columns))
    return written


def evaluation_figures(evaluation) -> tuple[dict, dict]:
    """An evaluation's figures as one flat record, and each figure's unit.

    Parameters
    ----------
    evaluation : PlantEvaluation

    Returns
    -------
    values : dict of str to float or str
        ``effluent.<channel>`` (its mean: flow-weighted, or a flow's average
        over time) and ``effluent.<channel>.load`` (none for a flow
        or a temperature);
        ``<section>.<figure>`` for every number of the energy, sludge,
        digester, dosing, indices, cost and carbon;
        ``limit_<i>`` (the value a limit judged, numbered as in
        ``compliance.csv``) with ``limit_<i>.passed``, and ``compliant``, both
        ``"true"`` / ``"false"`` as ``compliance.csv`` writes a pass, or
        ``"no discharge"`` for a limit (and ``compliant`` when every limit is
        one) on a stream that discharged nothing.
    units : dict of str to str
        The unit of each figure that has one.
    """
    data = _plain(evaluation.as_dict())
    values: dict = {}
    units: dict = {}
    for channel, entry in (data.get("effluent") or {}).items():
        values[f"effluent.{channel}"] = entry.get("mean")
        units[f"effluent.{channel}"] = entry.get("unit")
        # A flow has none, and a temperature's (flow times kelvin) means nothing.
        if channel != "T" and entry.get("load") is not None:
            values[f"effluent.{channel}.load"] = entry["load"]
            units[f"effluent.{channel}.load"] = entry.get("load_unit")
    for section in _FIGURE_SECTIONS:
        known = data["units"].get(section) or {}
        for key, value in (data.get(section) or {}).items():
            if isinstance(value, float):
                values[f"{section}.{key}"] = value
                units[f"{section}.{key}"] = known.get(key)
    for i, row in enumerate(data["compliance"], 1):
        values[f"limit_{i}"] = row["value"]
        units[f"limit_{i}"] = row["unit"]
        values[f"limit_{i}.passed"] = _passed_cell(row["passed"])
    if data["compliance"]:
        judged = any(row["passed"] is not None for row in data["compliance"])
        # Limits only on streams that discharged nothing met nothing.
        values["compliant"] = _cell(data["compliant"]) if judged else NO_DISCHARGE
    return values, {k: u for k, u in units.items() if u}


#: The sections of an evaluation whose numbers :func:`evaluation_figures` lists.
_FIGURE_SECTIONS = ("energy", "oxygen", "sludge", "digester", "dosing", "indices", "cost", "carbon")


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


def _passed_cell(value):
    """A limit's ``passed`` in ``compliance.csv``: ``true`` / ``false``, or
    ``no discharge`` when the stream never flowed (neither met nor exceeded)."""
    return NO_DISCHARGE if value is None else _cell(value)
