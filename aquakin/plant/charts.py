"""Charts of a plant's streams: a solution in memory or saved results, as one table.

A chart is made in two steps. The values are read into one table, the shape
:func:`~aquakin.study.read_results` replies in (``t``, ``columns`` keyed
``"<stream>.<channel>"``, ``units``, ``time_unit``): from a solution in memory
by :func:`solution_table`, or from saved results by :func:`saved_table`. Then
a builder such as :func:`stream_chart` turns the table into a
:class:`~aquakin.core.charts.ChartSpec`, so a chart of a run in memory and of
the same run saved are made by the same code. Draw a spec with
:func:`~aquakin.core.charts.to_svg` or :func:`~aquakin.core.charts.draw`.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from aquakin.core.charts import Axis, ChartSpec, Series
from aquakin.plant.measures import channel_name
from aquakin.plant.performance import channel_series
from aquakin.plant.results import PlantSolution
from aquakin.plant.saved.folder import SavedResults
from aquakin.plant.saved.index import plant_units
from aquakin.plant.saved.saving import influent_columns

__all__ = ["SERIES_TABLES", "saved_table", "solution_table", "stream_chart"]

#: The saved tables in time a stream's channels are read from, in the order a
#: channel is looked for: its measured channels first, then its flow, species
#: and temperature.
SERIES_TABLES = ("measured", "streams")
#: Kelvin at 0 °C: a table shows temperatures in °C, as saved results are read.
_ZERO_CELSIUS = 273.15


def solution_table(solution: PlantSolution, streams, channels, params=None) -> dict:
    """Channels of a solution's streams over time, as one table.

    Parameters
    ----------
    solution : PlantSolution
    streams : sequence of str
        Registered stream names or ``"unit.port"`` endpoints.
    channels : sequence
        For every stream: species, the measurements (``"Q"``, ``"T"``,
        ``"COD"``, ``"TN"``, ...), ``"BOD"`` (by
        :func:`~aquakin.plant.metrics.derived_BOD`) or measure expressions,
        each named as :func:`~aquakin.plant.measures.channel_name` names it.
    params : array-like, optional
        The parameter vector the solution was computed with (default: the
        plant's defaults).

    Returns
    -------
    dict
        ``{"t", "columns", "units", "time_unit"}``: the times, ``{"<stream>.<channel>":
        values}``, their units (from :func:`~aquakin.plant.saved.index.plant_units`)
        and the solution's time unit. Temperatures are in °C.

    Raises
    ------
    KeyError
        If a stream is unknown or a channel cannot be measured on its model.
    ValueError
        If ``"BOD"`` is asked of a model whose BOD is not determined.
    """
    plant = solution.plant
    params = plant.default_parameters() if params is None else params
    columns: dict = {}
    units: dict = {}
    for stream in streams:
        if stream in plant.influents:
            values, known = _influent(plant, solution, stream, channels)
        else:
            _, values, known = channel_series(plant, solution, params, stream, list(channels))
        for channel, v in values.items():
            columns[f"{stream}.{channel}"] = np.asarray(v, dtype=float)
            units[f"{stream}.{channel}"] = known.get(channel, "")
    return {
        "t": np.asarray(solution.t, dtype=float),
        "columns": columns,
        "units": units,
        "time_unit": solution.time_unit,
    }


def _influent(plant, solution, name: str, channels) -> tuple[dict, dict]:
    """An influent's ``channels`` over a solution and the plant's units for
    them: its flow, temperature and species, as saved results hold it.

    Raises
    ------
    KeyError
        For any other channel.
    """
    every = influent_columns(plant, solution.t_native)
    values = {}
    for channel in channels:
        column = f"{name}.{channel_name(channel)}"
        if column not in every:
            raise KeyError(
                f"{name} has no channel {channel_name(channel)!r} (an influent gives "
                "its flow Q, its temperature T and its species)"
            )
        # An influent's T is kept in kelvin; a stream's (channel_series) is in °C.
        kelvin = channel_name(channel) == "T"
        values[channel_name(channel)] = every[column] - _ZERO_CELSIUS if kelvin else every[column]
    return values, plant_units(plant, [name])[0].get(name, {})


def _table_of(index: dict, stream: str, channel: str) -> str:
    """The first of :data:`SERIES_TABLES` holding ``stream``'s ``channel``."""
    for table in SERIES_TABLES:
        groups = (index.get("tables", {}).get(table) or {}).get("groups") or {}
        if channel in groups.get(stream, []):
            return table
    raise KeyError(f"{stream} has no channel {channel!r}")


def saved_table(
    read: Callable[..., dict], index: dict, streams, channels, max_rows: int | None = None
) -> dict:
    """Channels of saved streams over time, as one table.

    Each channel is read from the first of :data:`SERIES_TABLES` that holds it,
    one read per table.

    Parameters
    ----------
    read : callable
        ``read(table, columns=..., every=...)``, a reader of the results
        (:meth:`SavedResults.read <aquakin.plant.saved.folder.SavedResults.read>`,
        or :func:`~aquakin.study.read_results` bound to a study).
    index : dict
        The results' index.
    streams, channels : sequence of str
        What to read: every channel of every stream.
    max_rows : int, optional
        Read only about this many rows, evenly thinned (a chart draws no more
        than it has pixels for). Default: every row.

    Returns
    -------
    dict
        As :func:`solution_table` returns.

    Raises
    ------
    KeyError
        If no table holds one of the channels.
    """
    wanted: dict[str, list[str]] = {}
    for stream in streams:
        for channel in channels:
            column = f"{stream}.{channel_name(channel)}"
            wanted.setdefault(_table_of(index, stream, channel_name(channel)), []).append(column)
    table: dict = {"t": [], "columns": {}, "units": {}, "time_unit": index.get("time_unit")}
    for name, columns in wanted.items():
        rows = index["tables"][name].get("rows") or 0
        every = max(1, math.ceil(rows / max_rows)) if max_rows else None
        reply = read(name, columns=columns, every=every)
        table["t"] = reply["t"]
        table["columns"].update(reply["columns"])
        table["units"].update(reply.get("units") or {})
    return table


def _common(values: list[str]) -> str:
    """The one value every entry shares, else ``""``."""
    return values[0] if values and all(v == values[0] for v in values) else ""


def stream_chart(source, streams, channels, *, params=None, max_rows: int | None = None):
    """A chart of channels of one or more streams over time.

    One series per stream and channel, all on one y-axis: the chart is titled
    with the channels and, when they share one, their unit. A series is named
    by its channel when there is one stream, by its stream when there is one
    channel, and by both otherwise.

    Parameters
    ----------
    source : PlantSolution, SavedResults or dict
        A solution in memory (read by :func:`solution_table`), saved results
        (read by :func:`saved_table`), or a table either gives.
    streams : str or sequence of str
        The streams.
    channels : str or sequence
        Their channels, as :func:`solution_table` takes them.
    params : array-like, optional
        A solution's parameter vector (see :func:`solution_table`).
    max_rows : int, optional
        For saved results: read about this many rows (see :func:`saved_table`).

    Returns
    -------
    ChartSpec

    Raises
    ------
    KeyError
        If a stream has no such channel.

    Examples
    --------
    >>> from aquakin.core.charts import to_svg
    >>> spec = stream_chart(solution, "effluent", ["SNH", "TN"])  # doctest: +SKIP
    >>> svg = to_svg(spec)  # doctest: +SKIP
    """
    streams = [streams] if isinstance(streams, str) else list(streams)
    channels = [channels] if isinstance(channels, str) else list(channels)
    if isinstance(source, PlantSolution):
        table = solution_table(source, streams, channels, params)
    elif isinstance(source, SavedResults):
        table = saved_table(source.read, source.index, streams, channels, max_rows)
    else:
        table = source
    names = [channel_name(c) for c in channels]
    columns = table.get("columns") or {}
    series = []
    for stream in streams:
        for channel in names:
            column = f"{stream}.{channel}"
            if column not in columns:
                raise KeyError(f"{stream} has no channel {channel!r}")
            if len(streams) == 1:
                label = channel
            else:
                label = stream if len(names) == 1 else f"{stream} {channel}"
            unit = (table.get("units") or {}).get(column, "")
            series.append(Series(label, table["t"], columns[column], unit=unit))
    unit = _common([s.unit for s in series])
    quantity = ", ".join(names)
    clock = table.get("time_unit") or ""
    return ChartSpec(
        series,
        x=Axis("time" if clock else "", clock, "t"),
        y=Axis(quantity if len(names) == 1 else "", unit),
        kind="time",
        title=quantity + (f" ({unit})" if unit else ""),
        description=f"{quantity} of {', '.join(streams)} over time",
    )
