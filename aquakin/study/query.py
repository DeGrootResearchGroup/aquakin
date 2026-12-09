"""Reading a slice of a study's results: the tables its index describes, by
column, time window and stride, or their statistics.

:func:`read_results` is how every front end reads a series (the editor's
charts, the assistant's ``query_results``, a script), so a long run is never
read whole to show one channel. :func:`~aquakin.study.study_results` gives
everything else.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np

from aquakin.plant.saved.common import ResultsError
from aquakin.plant.saved.index import DATA_TABLE, read_index, stream_units
from aquakin.plant.saved.reader import find_table, load_file, read_slice
from aquakin.study.common import RESULTS, STREAM_PREFIX, StudyError
from aquakin.study.rebuild import rebuild_run
from aquakin.study.scenarios import scenario_results
from aquakin.study.simulate import _flowsheet, simulate_index_inputs
from aquakin.study.study import _a, _folder, _index_inputs, load_study

__all__ = ["STREAM_PREFIX", "read_results"]


def read_results(
    path,
    table: str | None = None,
    *,
    columns=None,
    t=None,
    every: int | None = None,
    stats: bool = False,
    max_values: int | None = None,
    scenario: str | None = None,
) -> dict:
    """Read a study's results index, or a slice of one of its tables.

    Parameters
    ----------
    path : str or pathlib.Path
        The study folder.
    table : str, optional
        A table of the index (``"streams"``, ``"measured"``, ``"fitted"``,
        ``"data"``, ``"draws"``, ...), by name or file name; or
        ``"stream:<name>"``, a stream the run did not save, rebuilt from the
        unit states it did (a simulation in time that saved every unit's state,
        while the study is fresh). Without it, the index alone is returned.
    columns : str or sequence of str, optional
        The columns to read: names, or patterns such as ``"effluent.*"``
        (``*`` and ``?`` as in file names). Default: every column.
    t : (float, float), optional
        Only the rows with a time in this window (ends included), in the
        index's ``time_unit``. A table without a time axis refuses it.
    every : int, optional
        Only every ``every``-th row of those selected, the first included.
    stats : bool, optional
        Give each selected column's statistics instead of its values:
        ``min``, ``max``, ``mean``, ``p05``, ``p50``, ``p95``, ``final`` and,
        for a series in time, ``time_mean`` (the trapezoidal average over the
        rows selected); and for each stream that carries its flow, its
        concentrations' ``flow_weighted`` means and mean ``load``. Rows that
        are not finite are left out of them. Over a whole table they are read
        from ``statistics.yaml``, which the run wrote.
    max_values : int, optional
        Refuse a reply of more values than this (times included), saying how
        to narrow the request. Statistics are never refused.
    scenario : str, optional
        For a scenarios study, the scenario whose results are read: its index,
        or a table of it, as a simulation's are read.

    Returns
    -------
    dict
        Without ``table``, the index (``{"kind", "time_unit", "tables",
        "files"}``). With it: ``table``, ``layout``, ``rows`` (selected),
        ``time_unit``, ``units`` (``{column: unit}`` where known) and either
        ``t`` and ``columns`` (``{column: values}``, a value that is not finite
        as ``None``) or ``stats`` (``{column: {statistic: value}}``),
        ``t_range`` and, where a stream carries its flow, ``streams``
        (``{stream: {"flow_weighted": {channel: value}, "load": {channel:
        value}, "load_units": {channel: unit}}}``).

    Raises
    ------
    StudyError
        If the study has no results, the table is not in its index or is a
        matrix, a stream cannot be rebuilt (see ``table``), a column matches
        nothing, ``t`` is not a window ``[start, end]`` or is given for a table
        without times, ``every`` or ``max_values`` is below 1, the reply would
        exceed ``max_values``, or ``scenario`` names no
        scenario that ran (or the study is not a scenarios study).

    Examples
    --------
    >>> read_results("project/studies/week")  # doctest: +SKIP
    >>> read_results("project/studies/week", "streams",
    ...              columns="effluent.S*", t=(7, 14), stats=True)  # doctest: +SKIP
    """
    folder = _folder(path)
    study = load_study(folder)
    if not (folder / RESULTS).is_dir():
        raise StudyError(f"study {folder.name} has no results; run it first")
    out, index = _results_of(folder, study, scenario)
    if table is None:
        return index
    query = {"columns": columns, "t": t, "every": every, "stats": stats, "max_values": max_values}
    try:
        if table.startswith(STREAM_PREFIX):
            name, entry, (times, rebuilt) = _rebuilt_stream(folder, study, table, scenario)
            load = partial(_columns_of, times, rebuilt)
        else:
            name, entry = find_table(index, table)
            load = partial(_load, folder, study, out, name, entry)
        return read_slice(
            out, index, name, entry, load, query=query, matrix="study_results gives it whole"
        )
    except ResultsError as exc:
        raise StudyError(str(exc)) from exc


def _results_of(folder: Path, study, scenario: str | None) -> tuple[Path, dict]:
    """The results folder read, the study's or one scenario's, and its index."""
    out = folder / RESULTS
    if scenario is None:
        return out, read_index(out, lambda: _index_inputs(folder, study))
    if study.kind != "scenarios":
        raise StudyError(f"{_a(study.kind)} study has no scenarios; read it without scenario=")
    out = scenario_results(out, scenario)
    inputs = simulate_index_inputs(_flowsheet(folder, study), study)
    return out, read_index(out, lambda: inputs)


def _columns_of(times, columns: dict, names: list[str]):
    """``(times, {name: values})`` of the columns ``names`` of a table in memory."""
    return times, {n: columns[n] for n in names}


def _rebuilt_stream(folder: Path, study, table: str, scenario: str | None):
    """``(name, entry, (times, columns))`` of a stream a run did not save,
    rebuilt from the states it did (owner's decision): the plant the study ran,
    its parameters, each unit's state at every saved time, and the plant's own
    stream reconstruction, which the run used for the streams it saved.

    Raises
    ------
    StudyError
        Unless the run can be rebuilt (:func:`~aquakin.study.rebuild.rebuild_run`).
    """
    stream = table[len(STREAM_PREFIX) :]
    run = rebuild_run(folder, study, table, "a stream is rebuilt", "rebuild its streams", scenario)
    series = run.plant.stream(run.solution, stream, run.params)
    columns = {f"{stream}.Q": np.asarray(series.Q, dtype=float)}
    if series.T is not None:
        columns[f"{stream}.T"] = np.asarray(series.T, dtype=float)
    C = np.asarray(series.C, dtype=float)
    for i, species in enumerate(series.model.species):
        columns[f"{stream}.{species}"] = C[:, i]
    channels = [c[len(stream) + 1 :] for c in columns]
    units = stream_units(run.flowsheet, [stream])[0].get(stream, {})
    entry = {
        "layout": "trajectory",
        "columns": list(columns),
        "groups": {stream: channels},
        "units": {stream: {c: units[c] for c in channels if c in units}},
    }
    return table, entry, (np.asarray(run.solution.t, dtype=float), columns)


def _load(folder: Path, study, out: Path, name: str, entry: dict, names: list[str]):
    """``(times or None, {column: values})`` of the chosen columns."""
    if name == DATA_TABLE and "file" not in entry:
        observed = _index_inputs(folder, study).observations
        found = observed() if observed is not None else None
        if found is None:
            raise StudyError(f"study {folder.name} no longer has its data table")
        times, columns = found
        # A table deleted since the run leaves its experiment's columns out:
        # the data that is left still shows beside the fit.
        kept = {n: np.asarray(columns[n]) for n in names if n in columns}
        return np.asarray(times, dtype=float), kept
    return load_file(out, entry, names)
