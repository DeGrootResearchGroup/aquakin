"""The scenarios kind: one flowsheet run under several sets of parameter overrides.

A ``scenarios`` study names its runs one of two ways: ``scenarios`` (named sets
of overrides of plant parameters, ``"<unit>.<setting>"`` or
``"<model>.<param>"``) or ``sweep`` (one or two parameters over a list of
values or an even grid; two give every pair). Each override applies on top of
the study's own ``parameters``. Every run is a simulation with the study's
simulate settings (``time``, ``streams``, ``states``, ``boundaries``,
``observables``), written by the simulate runner into
``results/scenarios/<name>/``, which then reads like a simulate study's results.

A run that fails (a steady state that does not converge, a solve that stops) is
recorded with its error in ``scenarios.yaml`` and the others still run; the
study fails only when every one does. The plant is built once, so the runs
share its compiled solve.
"""

from __future__ import annotations

import itertools
import re
import shutil
from pathlib import Path

from aquakin.plant.saved.statistics import write_summaries
from aquakin.study.common import SCENARIOS_DIR, SCENARIOS_FILE, StudyError, _times
from aquakin.study.simulate import (
    _flowsheet,
    _initial_state,
    _run_simulate,
    simulate_index_inputs,
)
from aquakin.utils.result_files import write_yaml

__all__ = [
    "MAX_SWEPT",
    "run_scenarios",
    "scenario_overrides",
    "scenario_record",
    "scenario_results",
]

#: The most parameters a sweep varies together (their every combination is run).
MAX_SWEPT = 2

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
        return {name: dict(overrides) for name, overrides in study.scenarios.items()}
    if len(study.sweep) > MAX_SWEPT:
        raise StudyError(
            f"sweep: a sweep varies at most {MAX_SWEPT} parameters (it runs every "
            f"combination of their values); it names {len(study.sweep)}"
        )
    names = list(study.sweep)
    values = [_times(study.sweep[n]) for n in names]
    for name, vals in zip(names, values):
        if not vals:
            raise StudyError(f"sweep: {name} has no values")
    return {_sweep_name(point): dict(zip(names, point)) for point in itertools.product(*values)}


def _check_overrides(plant, study, runs: dict) -> None:
    """Every override names a parameter of the plant, checked before any run.

    Raises
    ------
    StudyError
        Naming the scenario and the plant's "did you mean" message.
    """
    for name, overrides in runs.items():
        try:
            plant.parameter_values({**study.parameters, **overrides})
        except KeyError as exc:
            raise StudyError(f"scenario {name!r}: {exc.args[0]}") from None


def run_scenarios(folder: Path, study, out: Path, progress) -> list[Path]:
    """Run every scenario of a scenarios study into ``out``.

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
        If an override names no parameter of the plant, or no scenario ran.
    """
    from aquakin.plant import Plant
    from aquakin.progress import report

    report(progress, "setup", 0, None, "building the plant")
    flowsheet = _flowsheet(folder, study)
    plant = Plant.from_spec(flowsheet)
    runs = scenario_overrides(study)
    _check_overrides(plant, study, runs)
    index_inputs = simulate_index_inputs(flowsheet, study)
    record: dict[str, dict] = {}
    written: list[Path] = []
    for i, (name, overrides) in enumerate(runs.items()):
        report(progress, "scenarios", i, len(runs), f"scenario {name}")
        params = plant.parameter_values({**study.parameters, **overrides})
        sub = out / SCENARIOS_DIR / name
        sub.mkdir(parents=True)
        try:
            y0 = _initial_state(plant, folder, study, params)
            files = _run_simulate(plant, folder, study, params, y0, sub, progress)
        except (StudyError, RuntimeError) as exc:
            # A steady state that does not converge, or a solve that stops:
            # this scenario's results are dropped and the others still run.
            shutil.rmtree(sub)
            record[name] = {"parameters": overrides, "outcome": "failed", "error": str(exc)}
            continue
        written += [*files, *write_summaries(sub, index_inputs)]
        record[name] = {"parameters": overrides, "outcome": "finished"}
    report(progress, "scenarios", len(runs), len(runs), "done")
    if not any(r["outcome"] == "finished" for r in record.values()):
        errors = "; ".join(f"{n}: {r['error']}" for n, r in record.items())
        raise StudyError(f"no scenario ran: {errors}")
    written.append(write_yaml(out / SCENARIOS_FILE, {"scenarios": record}))
    return written


def scenario_record(out: Path) -> dict[str, dict]:
    """Each run of a scenarios study's results, as ``scenarios.yaml`` records it.

    Parameters
    ----------
    out : pathlib.Path
        The study's results folder.

    Returns
    -------
    dict of str to dict
        ``{name: {"parameters", "outcome", "error"}}`` in the study's order
        (``error`` for a run that failed); empty when there is no record.
    """
    import yaml

    path = out / SCENARIOS_FILE
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text())
    record = data.get("scenarios") if isinstance(data, dict) else None
    return record if isinstance(record, dict) else {}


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
