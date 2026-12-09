"""Reading a slice of a folder of saved results: a table its index describes,
by column, time window and stride, or the statistics of that slice.

Every reader of saved results reads through :func:`read_slice`: a study's
:func:`~aquakin.study.read_results` and :func:`~aquakin.plant.saved.load_results`
alike, so a long run is never read whole to show one channel and the two give
the same reply for the same files.
"""

from __future__ import annotations

import fnmatch
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np

from aquakin.plant.saved.common import ResultsError, time_window
from aquakin.plant.saved.index import by_group, finite
from aquakin.plant.saved.statistics import (
    flow_columns,
    in_celsius,
    saved_statistics,
    select_statistics,
    table_statistics,
)
from aquakin.utils.result_files import read_table, read_trajectory


def find_table(index: dict, table: str) -> tuple[str, dict]:
    """The name and index entry of ``table``, given by name or by its file.

    Raises
    ------
    ResultsError
        If the index has no such table.
    """
    tables = index["tables"]
    if table in tables:
        return table, tables[table]
    for name, entry in tables.items():
        if entry.get("file") == table:
            return name, entry
    raise ResultsError(f"no table {table!r} in the results; the tables are {sorted(tables)}")


def load_file(out: Path, entry: dict, names: list[str]):
    """``(times or None, {column: values})`` of the columns ``names`` of the
    table file ``entry`` describes, in the results folder ``out``."""
    file = out / entry["file"]
    if entry["layout"] == "trajectory":
        return read_trajectory(file, names)
    table = read_table(file)
    return None, {n: np.asarray(table[n], dtype=object) for n in names}


def read_slice(
    out: Path,
    index: dict,
    name: str,
    entry: dict,
    load: Callable,
    *,
    query: dict,
    matrix: str,
) -> dict:
    """A slice of one table, or its statistics.

    Parameters
    ----------
    out : pathlib.Path
        The results folder (where ``statistics.yaml`` is).
    index : dict
        The folder's index.
    name, entry : str, dict
        The table and its index entry (:func:`find_table`, or a table built on
        request such as a rebuilt stream).
    load : callable
        ``load(names) -> (times or None, {column: values})``.
    query : dict
        ``columns``, ``t``, ``every``, ``stats`` and ``max_values``, as
        :func:`~aquakin.study.read_results` takes them.
    matrix : str
        How to read a matrix whole, said when one is asked for.

    Returns
    -------
    dict
        As :func:`~aquakin.study.read_results` returns it for a table.

    Raises
    ------
    ResultsError
        If the table is a matrix, a column matches nothing, ``t`` is not a
        window ``[start, end]`` or is given for a table without times,
        ``every`` or ``max_values`` is below 1, or the reply would exceed
        ``max_values``.
    """
    t, every, stats = query.get("t"), query.get("every"), query.get("stats", False)
    if entry["layout"] == "matrix":
        raise ResultsError(f"{name} is a matrix; {matrix}")
    if every is not None and every < 1:
        raise ResultsError(f"every must be 1 or more, not {every}")
    t = time_window(t)
    if query.get("max_values") is not None and query["max_values"] < 1:
        raise ResultsError(f"max_values must be 1 or more, not {query['max_values']}")
    names = _select(name, entry, query.get("columns"))
    reply = {
        "table": name,
        "layout": entry["layout"],
        "time_unit": None,
        "units": _units(entry, names),
    }
    saved = saved_statistics(out, name) if stats and t is None and every is None else None
    if saved is not None:
        reply["time_unit"] = index.get("time_unit")
        return {
            **reply,
            "rows": saved["rows"],
            "t_range": saved["t_range"],
            **select_statistics(saved, names),
        }
    wanted = names + [q for q in flow_columns(entry, names) if q not in names] if stats else names
    times, values = load(wanted)
    if t is not None:
        if times is None:
            raise ResultsError(f"{name} has no time axis to select a window of")
        keep = (times >= t[0]) & (times <= t[1])
        times, values = times[keep], {n: v[keep] for n, v in values.items()}
    if every is not None:
        times = None if times is None else times[::every]
        values = {n: v[::every] for n, v in values.items()}
    values = in_celsius(index["kind"], name, entry, values)
    reply["rows"] = int(times.size) if times is not None else len(next(iter(values.values())))
    reply["time_unit"] = index.get("time_unit") if times is not None else None
    if stats:
        reply["t_range"] = (
            None if times is None or not times.size else finite([times[0], times[-1]])
        )
        return reply | table_statistics(times, values, entry, names)
    count = reply["rows"] * (len(values) + (times is not None))
    max_values = query.get("max_values")
    if max_values is not None and count > max_values:
        stride = math.ceil(count / max_values)
        raise ResultsError(
            f"{name}: {reply['rows']} rows of {len(values)} columns is {count} values, more "
            f"than {max_values}; ask for fewer columns, a t window, every={stride}, or stats"
        )
    if times is not None:
        reply["t"] = finite(times.tolist())
    reply["columns"] = {n: [_cell(v) for v in values[n]] for n in values}
    return reply


def _cell(value):
    """A value as plain data: a finite float, ``None``, or a table's text."""
    if isinstance(value, str) or value is None:
        return value
    value = float(value)
    return value if math.isfinite(value) else None


def _select(name: str, entry: dict, columns) -> list[str]:
    """The columns of ``entry`` that ``columns`` names or matches, in table order."""
    available = list(entry["columns"])  # a trajectory's without its "t"
    if columns is None:
        return available
    wanted = [columns] if isinstance(columns, str) else list(columns)
    chosen: list[str] = []
    for pattern in wanted:
        found = [c for c in available if c == pattern or fnmatch.fnmatchcase(c, pattern)]
        if not found:
            groups = sorted(entry.get("groups") or {})
            hint = f"; its streams are {groups}" if groups else f"; its columns are {available}"
            raise ResultsError(f"no column of {name} matches {pattern!r}{hint}")
        chosen.extend(c for c in found if c not in chosen)
    return [c for c in available if c in chosen]


def _units(entry: dict, names: list[str]) -> dict:
    """``{column: unit}`` of the chosen columns, where the index knows it."""
    units = entry.get("units") or {}
    out = {}
    for group, channels in by_group(dict.fromkeys(names), list(entry.get("groups") or {})).items():
        for channel in channels:
            unit = (units.get(group) or {}).get(channel)
            if unit:
                out[f"{group}.{channel}"] = unit
    return out
