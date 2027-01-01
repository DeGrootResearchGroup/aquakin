"""Writing a plant's solution in time as a folder of saved results: the files a
``simulate`` study's run writes in ``results/``, and
:meth:`~aquakin.plant.PlantSolution.save` writes anywhere.

One writer for both, so a script's saved run reads exactly as a study's does
(:func:`~aquakin.plant.saved.load_results`, :func:`~aquakin.study.read_results`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from aquakin.plant.saved.common import (
    FINAL_STATE_FILE,
    MEASURED_FILE,
    PARAMETERS_FILE,
    STATES_DIR,
    STREAMS_FILE,
)
from aquakin.plant.saved.saving import (
    influent_columns,
    plant_outlets,
    saved_units,
    state_columns,
)
from aquakin.utils.result_files import write_named_values, write_trajectory


def saved_streams(plant, streams, boundaries: bool) -> list[str]:
    """The streams a simulation saves whole: ``streams``, then (with
    ``boundaries``) the plant's outlets they do not name."""
    names = list(streams)
    if boundaries:
        names += [s for s in plant_outlets(plant) if s not in names]
    return names


def channel_names(observable) -> list[str]:
    """The names a resolved observable's channels are reported under.

    A measure expression is reported under its own name, not the text that
    defines it, so ``"BOD5 = 0.65*[SS]"`` becomes the column ``"<stream>.BOD5"``.
    """
    from aquakin.plant.measures import channel_name

    if observable.channels is None:
        return []
    return [channel_name(c) for c in observable.channels]


def named_parameters(plant, params) -> dict[str, float]:
    """The plant's parameter vector ``params`` by name, ``{"<model>.<param>": value}``."""
    values = np.asarray(plant._coerce_params(params), dtype=float)
    return {name: float(values[plant.parameter_index(name)]) for name in plant.parameter_names()}


def measured_columns(plant, sol, observables, params) -> dict:
    """``{"<stream>.<channel>": values}`` of measured channels over a solution.

    Parameters
    ----------
    plant : Plant
    sol : PlantSolution
    observables : list of PlantObservable
    params : array-like
        The plant's parameter vector.
    """
    return series_columns(
        plant, lambda name: plant.stream(sol, name, params), observables, params, sol.state
    )


def series_columns(plant, stream_of, observables, params, states=None) -> dict:
    """``{"<stream>.<channel>": values}`` of measured channels over streams.

    Parameters
    ----------
    plant : Plant
    stream_of : callable
        ``stream_of(name)``: the :class:`~aquakin.plant.streams.StreamSeries`
        of a stream (a registered name or a ``"unit.port"``).
    observables : list of PlantObservable
    params : array-like
        The plant's parameter vector.
    states : array-like, optional
        The plant's flat state at the streams' times, ``(n_t, n_states)``,
        which an observable naming a unit reads its headspace species from;
        ``None`` where no state is kept (such an observable then raises).
    """
    from aquakin.plant.calibrate import _resolve_observable_columns, measured

    columns = {}
    resolved = _resolve_observable_columns(plant, observables)[0]
    for observable, (_, m) in zip(observables, resolved, strict=True):
        s = stream_of(observable.stream)
        values = np.asarray(measured(s.C, s.Q, s.T, m, params, states))
        names = channel_names(observable) or list(s.model.species)
        for j, channel in enumerate(names):
            columns[f"{observable.stream}.{channel}"] = values[:, j]
    return columns


def write_solution(
    out: Path,
    sol,
    params,
    *,
    streams=(),
    observables=(),
    states: str | list[str] = "all",
    boundaries: bool = True,
) -> list[Path]:
    """Write a solution in time as saved results, into the folder ``out``.

    Parameters
    ----------
    out : pathlib.Path
        The folder written (created if needed).
    sol : PlantSolution
        The solution; its plant names the streams, units and parameters.
    params : array-like
        The parameter vector it was solved with.
    streams : sequence of str
        Streams saved whole (``<stream>.<Q|T|species>`` in ``streams.csv``).
    observables : sequence of PlantObservable
        Measured channels (``measured.csv``).
    states : "all", "none" or list of str
        The units whose state over time is saved (``states/<unit>.csv``).
    boundaries : bool
        Also save the plant's outlets (as streams) and its influents.

    Returns
    -------
    list of pathlib.Path
        The files written: ``parameters.yaml`` and ``final_state.yaml`` always.

    Raises
    ------
    ResultsError
        If ``states`` names a unit without a state.
    """
    plant = sol.plant
    units = saved_units(plant, states)
    written = [write_named_values(out / PARAMETERS_FILE, named_parameters(plant, params))]
    columns = {}
    for name in saved_streams(plant, streams, boundaries):
        s = plant.stream(sol, name, params)
        columns[f"{name}.Q"] = s.Q
        if s.T is not None:
            columns[f"{name}.T"] = s.T
        for i, sp in enumerate(s.model.species):
            columns[f"{name}.{sp}"] = np.asarray(s.C)[:, i]
    if boundaries:  # after the streams named: the influents entering
        columns.update(influent_columns(plant, sol.t_native, params, sol._design))
    if columns:
        written.append(write_trajectory(out / STREAMS_FILE, sol.t, columns))
    if observables:
        measured = measured_columns(plant, sol, list(observables), params)
        written.append(write_trajectory(out / MEASURED_FILE, sol.t, measured))
    for unit, unit_columns in state_columns(plant, sol.state, units).items():
        written.append(write_trajectory(out / STATES_DIR / f"{unit}.csv", sol.t, unit_columns))
    final = np.asarray(sol.state)[-1]
    written.append(write_named_values(out / FINAL_STATE_FILE, plant.named_state(final)))
    return written
