"""The statistics of a study's series, written once at the end of a run as
``results/statistics.yaml`` and given by :func:`~aquakin.study.read_results`
with ``stats=True``.

Each series in time is summarized by its ``min``, ``max``, ``mean``, ``p05``,
``p50``, ``p95``, ``final`` and ``time_mean`` (the trapezoidal average over
time); a stream that carries its flow ``Q`` also has its concentrations'
``flow_weighted`` means (∫Q·C dt / ∫Q dt) and mean ``load`` (∫Q·C dt over the
time span). The run and the reader compute both through :func:`table_statistics`,
so a summary read from the file is the one a reader would compute.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from aquakin.core.temperature import ZERO_CELSIUS
from aquakin.plant.saved.common import INDEX_FILE, STATES_DIR, STATISTICS_FILE, STREAM_PREFIX
from aquakin.plant.saved.index import (
    DATA_TABLE,
    FITTED_TABLE,
    IndexInputs,
    build_index,
    by_group,
    finite,
)
from aquakin.utils.result_files import read_trajectory, write_yaml
from aquakin.utils.unit_convert import conversion_factor, per_cubic_metre
from aquakin.utils.yaml_text import load_yaml

#: The tables of a simulation whose temperature columns are shown in °C, with
#: each unit's states (``states/<unit>``) and a rebuilt stream; the files keep
#: the plant's kelvin, as :func:`~aquakin.study.study_results` shows a steady
#: state.
_CELSIUS_TABLES = ("streams", "measured")

#: The tables of a calibration whose temperature columns are shown in °C: its
#: fitted channels and the data they were fitted to, both on the plant's kelvin.
_FIT_TABLES = (FITTED_TABLE, DATA_TABLE)

_KEYS = ("min", "max", "mean", "p05", "p50", "p95", "final")


def in_celsius(kind: str, name: str, entry: dict, values: dict) -> dict:
    """``values`` with the temperature columns of a simulation's tables and of
    a calibration's fitted and data tables in °C (the others as they are), as
    :func:`~aquakin.plant.saved.index.plant_units` labels them."""
    simulated = kind == "simulate" and (
        name in _CELSIUS_TABLES or name.startswith((f"{STATES_DIR}/", STREAM_PREFIX))
    )
    if not (simulated or name in _FIT_TABLES):
        return values
    groups = entry.get("groups") or {}
    kelvin = {f"{g}.T" for g, channels in groups.items() if "T" in channels}
    return {n: v - ZERO_CELSIUS if n in kelvin else v for n, v in values.items()}


def table_statistics(times, values: dict, entry: dict, names: list[str]) -> dict:
    """The statistics of a table's columns ``names``.

    Parameters
    ----------
    times : numpy.ndarray or None
        The rows' times (``None``: a table without a time axis).
    values : dict
        ``{column: values}``, holding ``names`` and, for a flow-weighted mean,
        each stream's ``Q`` column.
    entry : dict
        The table's index entry (its ``groups`` and ``units``).
    names : list of str
        The columns to summarize.

    Returns
    -------
    dict
        ``{"stats": {column: {statistic: value}}}``, with ``"streams":
        {stream: {"flow_weighted": {channel: value}, "load": {channel: value},
        "load_units": {channel: unit}}}`` for the streams that carry ``Q``
        and a concentration among ``names``.
    """
    out: dict = {"stats": {n: column_statistics(values[n], times) for n in names}}
    streams = _flow_weighted(times, values, entry, names)
    if streams:
        out["streams"] = streams
    return out


def column_statistics(values, times) -> dict:
    """A column's statistics over its finite values (``None`` without any)."""
    numbers = np.array([_number(v) for v in values], dtype=float)
    ok = np.isfinite(numbers)
    if not ok.any():
        return dict.fromkeys(_KEYS + (("time_mean",) if times is not None else ()))
    kept = numbers[ok]
    p05, p50, p95 = np.percentile(kept, [5, 50, 95])
    out: dict[str, float | None] = {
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


def flow_columns(entry: dict, names: list[str]) -> list[str]:
    """The ``Q`` columns a flow-weighted mean of ``names`` needs (those of the
    streams among ``names`` that carry one)."""
    groups = entry.get("groups") or {}
    chosen = by_group(dict.fromkeys(names), list(groups))
    return [f"{g}.Q" for g in chosen if "Q" in groups.get(g, ())]


def _flow_weighted(times, values: dict, entry: dict, names: list[str]) -> dict:
    """Each stream's flow-weighted concentrations and mean loads (see
    :func:`table_statistics`); a concentration is a channel in ``…/m³`` or per
    another volume (``mg/L``), and a load is per day whatever clock the flow's unit is on."""
    if times is None:
        return {}
    groups = entry.get("groups") or {}
    units = entry.get("units") or {}
    out: dict = {}
    for group, channels in by_group(dict.fromkeys(names), list(groups)).items():
        flow = values.get(f"{group}.Q")
        known = units.get(group) or {}
        by_volume = {c: per_cubic_metre(known.get(c, "")) for c in channels}
        concentrations = [c for c in channels if by_volume[c][1].endswith("/m³")]
        if flow is None or not concentrations:
            continue
        q = np.asarray(flow, dtype=float)
        stream: dict = {"flow_weighted": {}, "load": {}}
        q_unit = known.get("Q", "")
        a_day = conversion_factor(q_unit, "m³/d") if q_unit.startswith("m³/") else None
        for channel in concentrations:
            weighted, load = _weighted(times, q, np.asarray(values[f"{group}.{channel}"]))
            stream["flow_weighted"][channel] = weighted
            scale = by_volume[channel][0] * (1.0 if a_day is None else a_day)
            stream["load"][channel] = None if load is None else load * scale
        if a_day is not None:
            stream["load_units"] = {
                c: f"{by_volume[c][1].removesuffix('/m³')}/d" for c in concentrations
            }
        out[group] = stream
    return out


def _weighted(times, q, c) -> tuple[float | None, float | None]:
    """``(∫Q·C dt / ∫Q dt, ∫Q·C dt / span)`` over the rows where both are finite."""
    c = np.asarray(c, dtype=float)
    ok = np.isfinite(q) & np.isfinite(c)
    t = times[ok]
    if t.size < 2 or t[-1] <= t[0]:
        return None, None
    mass = float(np.trapezoid(q[ok] * c[ok], t))
    volume = float(np.trapezoid(q[ok], t))
    return (mass / volume if volume > 0 else None), mass / float(t[-1] - t[0])


def _number(value) -> float:
    """A cell as a float (``nan`` for empty or text cells of a table)."""
    if value is None or isinstance(value, str):
        return math.nan
    return float(value)


def write_summaries(out: Path, inputs: IndexInputs) -> list[Path]:
    """Write a finished run's ``index.yaml`` and, when it has series in time,
    ``statistics.yaml`` into the results folder ``out``.

    Parameters
    ----------
    out : pathlib.Path
        The results folder.
    inputs : IndexInputs
        What the index needs beyond the files (:func:`~aquakin.study.index.build_index`).

    Returns
    -------
    list of pathlib.Path
        The files written.
    """
    index = build_index(out, inputs)
    written = []
    statistics = _statistics_of(out, index)
    if statistics is not None:
        written.append(write_yaml(out / STATISTICS_FILE, statistics))
        index["files"] = sorted([*index["files"], STATISTICS_FILE])
    written.append(write_yaml(out / INDEX_FILE, index))
    return written


def _statistics_of(out: Path, index: dict) -> dict | None:
    """The statistics of every series in time the results folder ``out`` holds,
    as ``statistics.yaml`` stores them, or ``None`` when it holds none."""
    tables = {}
    for name, entry in index["tables"].items():
        if entry["layout"] != "trajectory" or "file" not in entry:
            continue
        times, values = read_trajectory(out / entry["file"])
        values = in_celsius(index["kind"], name, entry, values)
        summary = table_statistics(times, values, entry, list(entry["columns"]))
        tables[name] = {
            "rows": int(times.size),
            "t_range": finite([times[0], times[-1]]) if times.size else None,
            **summary,
        }
    if not tables:
        return None
    return {"kind": index["kind"], "time_unit": index.get("time_unit"), "tables": tables}


def saved_statistics(out: Path, name: str) -> dict | None:
    """The statistics ``out/statistics.yaml`` holds for table ``name``, or
    ``None`` (no file: a run by an earlier aquakin, or a table it has none of)."""
    file = out / STATISTICS_FILE
    if not file.is_file():
        return None
    return (load_yaml(file.read_text(encoding="utf-8")).get("tables") or {}).get(name)


def select_statistics(saved: dict, names: list[str]) -> dict:
    """A table's saved statistics (:func:`saved_statistics`) for its columns
    ``names`` alone, as :func:`table_statistics` gives them."""
    out: dict = {"stats": {n: saved["stats"][n] for n in names}}
    chosen = by_group(dict.fromkeys(names), list(saved.get("streams") or {}))
    streams = {}
    for group, stream in (saved.get("streams") or {}).items():
        kept = [c for c in stream["flow_weighted"] if c in chosen.get(group, {})]
        if kept:
            streams[group] = {key: {c: values[c] for c in kept} for key, values in stream.items()}
    if streams:
        out["streams"] = streams
    return out
