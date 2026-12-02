"""Reading a slice of a study's results: the tables its index describes, by
column, time window and stride, or their statistics.

:func:`read_results` is how every front end reads a series (the editor's
charts, the assistant's ``query_results``, a script), so a long run is never
read whole to show one channel. :func:`~aquakin.study.study_results` gives
everything else.
"""

from __future__ import annotations

import fnmatch
import math
from pathlib import Path

import numpy as np

from aquakin.study.common import RESULTS, StudyError
from aquakin.study.index import DATA_TABLE, by_group, finite, read_index
from aquakin.study.study import _folder, _index_inputs, load_study
from aquakin.utils.result_files import read_table, read_trajectory

__all__ = ["read_results"]

#: The tables of a simulation whose temperature columns are shown in °C (the
#: files keep the plant's kelvin, as :func:`~aquakin.study.study_results` does).
_CELSIUS_TABLES = ("streams", "measured")


def read_results(
    path,
    table: str | None = None,
    *,
    columns=None,
    t=None,
    every: int | None = None,
    stats: bool = False,
    max_values: int | None = None,
) -> dict:
    """Read a study's results index, or a slice of one of its tables.

    Parameters
    ----------
    path : str or pathlib.Path
        The study folder.
    table : str, optional
        A table of the index (``"streams"``, ``"measured"``, ``"fitted"``,
        ``"data"``, ``"draws"``, ...), by name or file name. Without it, the
        index alone is returned.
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
        rows selected). Rows that are not finite are left out of them.
    max_values : int, optional
        Refuse a reply of more values than this (times included), saying how
        to narrow the request. Statistics are never refused.

    Returns
    -------
    dict
        Without ``table``, the index (``{"kind", "time_unit", "tables",
        "files"}``). With it: ``table``, ``layout``, ``rows`` (selected),
        ``time_unit``, ``units`` (``{column: unit}`` where known) and either
        ``t`` and ``columns`` (``{column: values}``, a value that is not finite
        as ``None``) or ``stats`` (``{column: {statistic: value}}``) and
        ``t_range``.

    Raises
    ------
    StudyError
        If the study has no results, the table is not in its index or is a
        matrix, a column matches nothing, ``t`` is given for a table without
        times, ``every`` is below 1, or the reply would exceed ``max_values``.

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
    index = read_index(folder, lambda: _index_inputs(folder, study))
    if table is None:
        return index
    name, entry = _entry(index, table)
    if entry["layout"] == "matrix":
        raise StudyError(f"{name} is a matrix; study_results gives it whole")
    if every is not None and every < 1:
        raise StudyError(f"every must be 1 or more, not {every}")
    names = _select(name, entry, columns)
    times, values = _load(folder, study, name, entry, names)
    if t is not None:
        if times is None:
            raise StudyError(f"{name} has no time axis to select a window of")
        keep = (times >= float(t[0])) & (times <= float(t[1]))
        times, values = times[keep], {n: v[keep] for n, v in values.items()}
    if every is not None:
        times = None if times is None else times[::every]
        values = {n: v[::every] for n, v in values.items()}
    if index["kind"] == "simulate" and name in _CELSIUS_TABLES:
        groups = entry.get("groups") or {}
        for n in _channel_columns(groups, "T"):
            if n in values:
                values[n] = values[n] - 273.15
    reply = {
        "table": name,
        "layout": entry["layout"],
        "rows": len(next(iter(values.values()))) if values else _rows(times),
        "time_unit": index.get("time_unit") if times is not None else None,
        "units": _units(entry, names),
    }
    if stats:
        reply["t_range"] = (
            None if times is None or not times.size else finite([times[0], times[-1]])
        )
        reply["stats"] = {n: _statistics(v, times) for n, v in values.items()}
        return reply
    count = reply["rows"] * (len(values) + (times is not None))
    if max_values is not None and count > max_values:
        stride = math.ceil(count / max_values)
        raise StudyError(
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


def _entry(index: dict, table: str) -> tuple[str, dict]:
    """The index entry of ``table``, named or by its file."""
    tables = index["tables"]
    if table in tables:
        return table, tables[table]
    for name, entry in tables.items():
        if entry.get("file") == table:
            return name, entry
    raise StudyError(f"no table {table!r} in the results; the tables are {sorted(tables)}")


def _select(name: str, entry: dict, columns) -> list[str]:
    """The columns of ``entry`` that ``columns`` names or matches, in table order."""
    available = list(entry["columns"])
    if entry["layout"] == "trajectory" and "t" in available:
        available.remove("t")
    if columns is None:
        return available
    wanted = [columns] if isinstance(columns, str) else list(columns)
    chosen: list[str] = []
    for pattern in wanted:
        found = [c for c in available if c == pattern or fnmatch.fnmatchcase(c, pattern)]
        if not found:
            groups = sorted(entry.get("groups") or {})
            hint = f"; its streams are {groups}" if groups else f"; its columns are {available}"
            raise StudyError(f"no column of {name} matches {pattern!r}{hint}")
        chosen.extend(c for c in found if c not in chosen)
    return [c for c in available if c in chosen]


def _load(folder: Path, study, name: str, entry: dict, names: list[str]):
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
    file = folder / RESULTS / entry["file"]
    if entry["layout"] == "trajectory":
        return read_trajectory(file, names)
    table = read_table(file)
    return None, {n: np.asarray(table[n], dtype=object) for n in names}


def _channel_columns(groups: dict, channel: str) -> list[str]:
    return [f"{g}.{channel}" for g, channels in groups.items() if channel in channels]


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


def _rows(times) -> int:
    return 0 if times is None else int(times.size)


def _statistics(values, times) -> dict:
    """A column's statistics over its finite values (``None`` without any)."""
    numbers = np.array([_number(v) for v in values], dtype=float)
    ok = np.isfinite(numbers)
    if not ok.any():
        keys = ("min", "max", "mean", "p05", "p50", "p95", "final")
        return dict.fromkeys(keys + (("time_mean",) if times is not None else ()))
    kept = numbers[ok]
    p05, p50, p95 = np.percentile(kept, [5, 50, 95])
    out = {
        "min": float(kept.min()),
        "max": float(kept.max()),
        "mean": float(kept.mean()),
        "p05": float(p05),
        "p50": float(p50),
        "p95": float(p95),
        "final": float(kept[-1]),
    }
    if times is not None:
        span = times[ok]
        out["time_mean"] = (
            float(np.trapezoid(kept, span) / (span[-1] - span[0]))
            if span.size > 1 and span[-1] > span[0]
            else None
        )
    return out


def _number(value) -> float:
    """A cell as a float (``nan`` for empty or text cells of a table)."""
    if value is None or isinstance(value, str):
        return math.nan
    return float(value)
