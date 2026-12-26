"""A simulate study's plant and its run: the steady state, or a run in time.

The pieces of a flowsheet study that build its plant (:func:`_plant_set_up`,
from the flowsheet :func:`_flowsheet` gives and the influents the study feeds
itself, :func:`study_plant`) and run a simulation into a results
folder (:func:`_run_simulate`), shared by the ``simulate`` kind and the other
kinds that simulate the plant. ``study`` arguments are a study's settings
(:class:`aquakin.study.study._Study`).
"""

from __future__ import annotations

import warnings
from pathlib import Path

from aquakin.plant.saved.common import ResultsError
from aquakin.plant.saved.index import IndexInputs
from aquakin.plant.saved.saving import saved_units
from aquakin.plant.saved.writer import (
    channel_names,
    named_parameters,
    saved_streams,
    write_solution,
)
from aquakin.plant.steady_report import SteadyStateWarning
from aquakin.study.common import (
    FINAL_STATE_FILE,
    FROZEN_FILE,
    MEASURED_STEADY_FILE,
    PARAMETERS_FILE,
    SNAPSHOT,
    SPEC_FILE,
    STREAMS_STEADY_FILE,
    StudyError,
    _times,
)
from aquakin.study.influents import StudyPlant
from aquakin.study.integrator import solve_arguments
from aquakin.utils.result_files import read_named_values, write_named_values


def _flowsheet(folder: Path, study) -> Path:
    """The spec the study builds its plant from: the snapshot when frozen."""
    if (folder / FROZEN_FILE).is_file():
        return folder / SNAPSHOT / SPEC_FILE
    return (folder / study.flowsheet).resolve()


def study_plant(folder: Path, study) -> StudyPlant:
    """The plant a flowsheet study runs: its flowsheet (:func:`_flowsheet`),
    with each influent the study names fed from its table in the study folder."""
    tables = {name: (folder / table).resolve() for name, table in study.influents.items()}
    return StudyPlant(_flowsheet(folder, study), tables)


def simulate_index_inputs(flowsheet: Path, study) -> IndexInputs:
    """What a simulation's results index needs beyond its files: the streams
    its series are named after, the flowsheet their units come from and the
    unit of their times (:mod:`aquakin.plant.saved.index`)."""
    groups = [*study.streams, *(o.stream for o in study.observables)]
    time_unit = study.time.time_unit if study.time is not None else None
    return IndexInputs("simulate", list(dict.fromkeys(groups)), flowsheet, time_unit)


def _channels(observable):
    from aquakin.plant import Measure, PlantObservable

    channels = None
    if observable.channels is not None:
        channels = tuple(
            c
            if isinstance(c, str)
            else Measure(
                c.measure, c.weights, keywords=c.keywords, flow=c.flow, temperature=c.temperature
            )
            for c in observable.channels
        )
    return PlantObservable(observable.stream, channels)


def _steady_state(plant, params, y0, what: str):
    """The plant's steady state, refused with the states still changing when it
    did not converge (``what`` names it in the error)."""
    with warnings.catch_warnings():
        # The study stops with the text of the solve's warning.
        warnings.simplefilter("error", SteadyStateWarning)
        try:
            result = plant.steady_state(params, y0=y0)
        except SteadyStateWarning as unsteady:
            raise StudyError(f"{what} did not converge. {unsteady.detail}") from None
    if not bool(result.converged):
        raise StudyError(f"{what} did not converge")
    return result


def _initial_state(plant, folder: Path, study, params):
    if study.initial_state == "default":
        return plant.initial_state()
    if study.initial_state == "steady":
        return _steady_state(
            plant, params, None, "the steady state used as the initial state"
        ).state
    path = folder / study.initial_state
    if not path.is_file():
        raise StudyError(f"initial_state: {path} does not exist")
    return plant.state_from_named(read_named_values(path))


def _run_simulate(plant, folder: Path, study, params, y0, out: Path, progress) -> list[Path]:
    import numpy as np

    from aquakin.plant.calibrate import _resolve_observable_columns, measured
    from aquakin.progress import report

    observables = [_channels(o) for o in study.observables]
    if study.time is None:
        written = [write_named_values(out / PARAMETERS_FILE, named_parameters(plant, params))]
        resolved = _resolve_observable_columns(plant, observables)[0] if observables else ()
        saved = saved_streams(plant, study.streams, study.boundaries)
        report(progress, "simulate", 0, 1, "finding the steady state")
        result = _steady_state(plant, params, y0, "the steady state")
        state = result.state
        outputs = plant.outputs_at(0.0, state, params)
        streams = {}
        for name in saved:
            s = _stream_of(plant, outputs, name)
            values = {"Q": s.Q, **{sp: s.C[i] for i, sp in enumerate(s.model.species)}}
            if s.scalars.get("T") is not None:
                values["T"] = s.scalars["T"]
            streams[name] = values
        if streams:
            written.append(write_named_values(out / STREAMS_STEADY_FILE, streams))
        if resolved:
            channels = {}
            for observable, (endpoint, m) in zip(observables, resolved, strict=True):
                s = outputs[plant._parse_endpoint(endpoint, role="source")]
                values = np.asarray(measured(s.C, s.Q, s.scalars.get("T"), m, params, state))
                names = channel_names(observable) or list(s.model.species)
                channels[observable.stream] = dict(zip(names, values, strict=True))
            written.append(write_named_values(out / MEASURED_STEADY_FILE, channels))
        written.append(write_named_values(out / FINAL_STATE_FILE, plant.named_state(state)))
        return written

    units = _saved_units(plant, study.states)
    t_eval = None if study.time.t_eval is None else np.asarray(_times(study.time.t_eval))
    report(progress, "simulate", 0, 1, "solving")
    sol = plant.solve(
        study.time.t_span,
        t_eval=t_eval,
        params=params,
        y0=y0,
        time_unit=study.time.time_unit,
        **solve_arguments(study),
    )
    report(progress, "simulate", 1, 1, "writing the results")
    return write_solution(
        out,
        sol,
        params,
        streams=study.streams,
        observables=observables,
        states=units,
        boundaries=study.boundaries,
    )


def _saved_units(plant, states) -> list[str]:
    """The units whose state a run saves (:func:`~aquakin.plant.saved.saving.saved_units`),
    a unit that is not in the plant refused as a study's error."""
    try:
        return saved_units(plant, states)
    except ResultsError as exc:
        raise StudyError(str(exc)) from exc


def _stream_of(plant, outputs: dict, name: str):
    """The stream ``name`` (a stream's name, a ``unit.port``, or a unit with one
    output) in an output sweep (:meth:`~aquakin.plant.Plant.outputs_at`)."""
    return outputs[plant._parse_endpoint(plant.named_streams.get(name, name), role="source")]


def _plant_set_up(folder: Path, study):
    """A flowsheet study's plant, parameters and initial state."""
    import numpy as np

    plant = study_plant(folder, study).build()
    params = plant.parameter_values(study.parameters) if study.parameters else None
    params = plant.default_parameters() if params is None else params
    return plant, params, np.asarray(_initial_state(plant, folder, study, params))
