"""The scenarios kind: one flowsheet run under several sets of parameter overrides.

A ``scenarios`` study names its runs one of two ways: ``scenarios`` (named sets
of overrides of plant parameters, ``"<unit>.<setting>"`` or
``"<model>.<param>"``, and optionally ``influents``, the scenario's own
influent tables) or ``sweep`` (one or two parameters over a list of values or an
even grid; two give every pair). Each override applies on top of the study's own
``parameters``, and a scenario's tables on top of the study's ``influents``. Every run is a simulation with the study's
simulate settings (``time``, ``streams``, ``states``, ``boundaries``,
``observables``), written by the simulate runner into
``results/scenarios/<name>/``, which then reads like a simulate study's results.

A run that fails (a steady state that does not converge, a solve that stops) is
recorded with its error in ``scenarios.yaml`` and the others still run; the
study fails only when every one does. The plant is built once per set of
influent tables, so the runs that share their tables share its compiled solve.
"""

from __future__ import annotations

import itertools
import re
import shutil
from pathlib import Path

from aquakin.plant import Plant
from aquakin.plant.saved.statistics import write_summaries
from aquakin.plant.saved.writer import named_parameters
from aquakin.study.common import (
    COMPARISON_FILE,
    SCENARIOS_DIR,
    SCENARIOS_FILE,
    StudyError,
    _times,
)
from aquakin.study.evaluation import (
    evaluation_figures,
    evaluation_settings,
    evaluator,
    write_evaluation,
)
from aquakin.study.influents import StudyPlant
from aquakin.study.simulate import (
    _initial_state,
    _run_simulate,
    simulate_index_inputs,
    study_plant,
)
from aquakin.utils.result_files import read_table, write_table, write_yaml
from aquakin.utils.run_warnings import raised_in
from aquakin.utils.yaml_text import load_yaml

__all__ = [
    "MAX_SWEPT",
    "run_scenarios",
    "scenario_comparison",
    "scenario_influents",
    "scenario_overrides",
    "scenario_plant",
    "scenario_record",
    "scenario_results",
]

#: The most parameters a sweep varies together (their every combination is run).
MAX_SWEPT = 2

#: The key of a scenario that names its own influent tables, beside its parameter
#: values (a parameter's name always holds a dot, so none can take it).
INFLUENTS = "influents"

#: A scenario's name: a folder name on every system.
_NAME = re.compile(r"[A-Za-z0-9_.-]+")


def _sweep_name(values) -> str:
    """A sweep point's name: its values, in the sweep's order, joined by commas."""
    return ",".join(repr(float(v)) for v in values)


def scenario_overrides(study) -> dict[str, dict[str, float]]:
    """Each run of a scenarios study and the parameters it overrides, in order.

    Parameters
    ----------
    study
        The study's settings, with ``scenarios`` or ``sweep``.

    Returns
    -------
    dict of str to dict of str to float
        ``{name: {parameter: value}}``: a scenario's own overrides, or a sweep
        point's values (named by :func:`_sweep_name`), without the study's
        ``parameters``.

    Raises
    ------
    StudyError
        If the study gives both or neither, a scenario's name is not a folder
        name, or a sweep varies too many parameters or gives one no value.
    """
    if bool(study.scenarios) == bool(study.sweep):
        raise StudyError(
            "a scenarios study gives either scenarios (named sets of overrides) or a "
            "sweep (parameters over values), and not both"
        )
    if study.scenarios:
        for name in study.scenarios:
            if not _NAME.fullmatch(name) or name in (".", ".."):
                raise StudyError(
                    f"scenarios: {name!r} is not a scenario name: use letters, digits, "
                    f"'_', '-' and '.' (it names the scenario's results folder)"
                )
        return {
            name: {k: v for k, v in scenario.items() if k != INFLUENTS}
            for name, scenario in study.scenarios.items()
        }
    if len(study.sweep) > MAX_SWEPT:
        raise StudyError(
            f"sweep: a sweep varies at most {MAX_SWEPT} parameters (it runs every "
            f"combination of their values); it names {len(study.sweep)}"
        )
    names = list(study.sweep)
    values = [_times(study.sweep[n]) for n in names]
    for name, vals in zip(names, values, strict=True):
        if not vals:
            raise StudyError(f"sweep: {name} has no values")
    return {
        _sweep_name(point): dict(zip(names, point, strict=True))
        for point in itertools.product(*values)
    }


def scenario_influents(study) -> dict[str, dict[str, str]]:
    """Each named scenario's own influent tables.

    Parameters
    ----------
    study
        The study's settings.

    Returns
    -------
    dict of str to dict of str to str
        ``{name: {influent unit: table}}``, the tables relative to the study
        folder, for each scenario that names any; a sweep's points name none.
    """
    return {
        name: dict(scenario[INFLUENTS])
        for name, scenario in study.scenarios.items()
        if scenario.get(INFLUENTS)
    }


def scenario_plant(folder: Path, study, name: str) -> StudyPlant:
    """The plant the run ``name`` of a scenarios study runs: the study's, with
    the scenario's own influent tables in place of the study's for the
    influents it names.

    Parameters
    ----------
    folder : pathlib.Path
        The study folder.
    study
        Its settings.
    name : str
        The scenario (or sweep point).

    Returns
    -------
    StudyPlant
    """
    base = study_plant(folder, study)
    own = scenario_influents(study).get(name, {})
    tables = {unit: (folder / table).resolve() for unit, table in own.items()}
    return StudyPlant(base.flowsheet, {**base.influents, **tables})


def _plants(folder: Path, study, runs: dict) -> dict:
    """Each run's target and plant, a plant built once per set of tables and
    checked before any run: every override names a parameter of it.

    Raises
    ------
    StudyError
        Naming the scenario: an influent that is not one of the flowsheet,
        or the plant's "did you mean" message for an override.
    """
    built: dict[tuple, Plant] = {}
    plants = {}
    for name, overrides in runs.items():
        target = scenario_plant(folder, study, name)
        key = tuple(sorted(target.influents.items()))
        try:
            if key not in built:
                built[key] = target.build()
            built[key].parameter_values({**study.parameters, **overrides})
        except StudyError as exc:
            raise StudyError(f"scenario {name!r}: {exc}") from None
        except KeyError as exc:
            raise StudyError(f"scenario {name!r}: {exc.args[0]}") from None
        plants[name] = (target, built[key])
    return plants


def run_scenarios(folder: Path, study, out: Path, progress) -> list[Path]:
    """Run every scenario of a scenarios study into ``out``, evaluate each run
    and tabulate them.

    Parameters
    ----------
    folder : pathlib.Path
        The study folder.
    study
        Its settings.
    out : pathlib.Path
        The folder the run writes its results into.
    progress : callable or None
        Told of each scenario, and of each run's own steps.

    Returns
    -------
    list of pathlib.Path
        The files written.

    Raises
    ------
    StudyError
        If an override names no parameter of the plant, the evaluation
        settings do not suit the runs (a window on a steady state), a run's
        evaluation is refused, or no scenario ran.
    """
    from aquakin.progress import report

    report(progress, "setup", 0, None, "building the plant")
    runs = scenario_overrides(study)
    plants = _plants(folder, study, runs)
    own_tables = scenario_influents(study)
    settings = evaluation_settings(study, study.time is None, "each scenario is")
    index_inputs = simulate_index_inputs(study_plant(folder, study).flowsheet, study)
    # Every row gives each parameter any scenario overrides (a baseline's own
    # value included), so the table compares like with like.
    varied = list(dict.fromkeys(p for overrides in runs.values() for p in overrides))
    record: dict[str, dict] = {}
    rows: dict[str, dict] = {}
    units: dict[str, str] = {}
    written: list[Path] = []
    for i, (name, overrides) in enumerate(runs.items()):
        report(progress, "scenarios", i, len(runs), f"scenario {name}")
        target, plant = plants[name]
        given: dict[str, dict] = {"parameters": overrides}
        if name in own_tables:
            given["influents"] = own_tables[name]
        params = plant.parameter_values({**study.parameters, **overrides})
        named = named_parameters(plant, params)
        # One it varies beside another's table may not be a parameter of this
        # plant (``feed.T_offset``, where this feed has no temperature).
        rows[name] = {p: named[p] for p in varied if p in named}
        sub = out / SCENARIOS_DIR / name
        sub.mkdir(parents=True)
        try:
            with raised_in("scenarios", name):
                y0 = _initial_state(plant, folder, study, params)
                files = _run_simulate(plant, folder, study, params, y0, sub, progress)
        except (StudyError, RuntimeError) as exc:
            # A steady state that does not converge, or a solve that stops:
            # this scenario's results are dropped and the others still run.
            shutil.rmtree(sub)
            record[name] = {**given, "outcome": "failed", "error": str(exc)}
            continue
        with raised_in("scenarios", name):
            evaluation = _evaluate(sub, target, study, name, settings)
        figures, figure_units = evaluation_figures(evaluation)
        rows[name] |= figures
        units |= figure_units
        files += write_evaluation(sub, evaluation)
        written += [*files, *write_summaries(sub, index_inputs)]
        record[name] = {**given, "outcome": "finished"}
    report(progress, "scenarios", len(runs), len(runs), "done")
    if not any(r["outcome"] == "finished" for r in record.values()):
        errors = "; ".join(f"{n}: {r['error']}" for n, r in record.items())
        raise StudyError(f"no scenario ran: {errors}")
    written.append(write_yaml(out / SCENARIOS_FILE, {"scenarios": record, "units": units}))
    written.append(write_table(out / COMPARISON_FILE, _comparison(record, rows)))
    return written


def _evaluate(results: Path, target: StudyPlant, study, name: str, settings):
    """One run's evaluation, as an evaluate study evaluates a simulation.

    Raises
    ------
    StudyError
        If it is refused (a window with no saved time, a channel or limit its
        streams cannot give): the same settings would refuse every run.
    """
    try:
        return evaluator(results, target, study, f"scenario {name}", settings)()
    except (ValueError, KeyError) as exc:
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        raise StudyError(f"the evaluation of scenario {name!r}: {message}") from exc


def _comparison(record: dict, rows: dict) -> dict[str, list]:
    """The comparison table's columns: each scenario's name, outcome, the
    values of the parameters any scenario overrides, then every figure in the
    order first given; a cell a scenario has no value for is empty."""
    columns = list(dict.fromkeys(c for row in rows.values() for c in row))
    table: dict[str, list] = {
        "scenario": list(record),
        "outcome": [r["outcome"] for r in record.values()],
    }
    for column in columns:
        table[column] = [rows[name].get(column) for name in record]
    return table


def scenario_record(out: Path) -> dict[str, dict]:
    """Each run of a scenarios study's results, as ``scenarios.yaml`` records it.

    Parameters
    ----------
    out : pathlib.Path
        The study's results folder.

    Returns
    -------
    dict of str to dict
        ``{name: {"parameters", "influents", "outcome", "error"}}`` in the
        study's order (``influents`` for a scenario with tables of its own,
        ``error`` for a run that failed); empty when there is no record.
    """
    record = _scenarios_file(out).get("scenarios")
    return record if isinstance(record, dict) else {}


def _scenarios_file(out: Path) -> dict:
    """``scenarios.yaml`` as written, empty when there is none."""

    path = out / SCENARIOS_FILE
    if not path.is_file():
        return {}
    data = load_yaml(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def scenario_comparison(out: Path) -> tuple[dict[str, dict], dict[str, str]]:
    """A scenarios study's comparison table, by scenario, and its figures' units.

    Parameters
    ----------
    out : pathlib.Path
        The study's results folder.

    Returns
    -------
    rows : dict of str to dict
        ``{name: {column: value}}`` in the study's order: each overridden
        parameter's value and each figure of the run's evaluation (``None``
        where the run has none, as a failed run's figures).
    units : dict of str to str
        Each figure's unit, where it has one.
    """
    path = out / COMPARISON_FILE
    if not path.is_file():
        return {}, {}
    table = read_table(path)
    # The names are taken from the record, in the order the table was written:
    # the table reader would read a sweep point's name ("1.5") as a number.
    names = list(scenario_record(out))
    columns = [c for c in table if c not in ("scenario", "outcome")]
    rows = {name: {c: table[c][i] for c in columns} for i, name in enumerate(names)}
    units = _scenarios_file(out).get("units")
    return rows, units if isinstance(units, dict) else {}


def scenario_results(out: Path, name: str) -> Path:
    """The results folder of the scenario ``name`` of a scenarios study's results.

    Parameters
    ----------
    out : pathlib.Path
        The study's results folder.
    name : str
        The scenario.

    Returns
    -------
    pathlib.Path

    Raises
    ------
    StudyError
        If the study has no such scenario, or that scenario failed.
    """
    record = scenario_record(out)
    if name not in record:
        raise StudyError(f"no scenario {name!r}: the scenarios are {', '.join(record)}")
    if record[name].get("outcome") != "finished":
        raise StudyError(f"scenario {name!r} failed, so it has no results: {record[name]['error']}")
    return out / SCENARIOS_DIR / name
