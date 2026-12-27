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

from aquakin.core.charts import Axis, ChartSpec, Reference, Series, Span
from aquakin.core.temperature import ZERO_CELSIUS
from aquakin.plant.measures import channel_name
from aquakin.plant.performance import (
    Limit,
    channel_series,
    check_limit,
    limit_inputs,
    limit_periods,
    negative_mean,
)
from aquakin.plant.results import PlantSolution
from aquakin.plant.saved.common import in_window, time_window
from aquakin.plant.saved.folder import SavedResults
from aquakin.plant.saved.index import plant_units
from aquakin.plant.saved.saving import influent_columns
from aquakin.plant.solution_parameters import solution_parameters
from aquakin.plant.solved_plant import solved_plant

__all__ = [
    "SERIES_TABLES",
    "comparison_chart",
    "compliance_chart",
    "saved_table",
    "solution_table",
    "stream_chart",
]

#: The saved tables in time a stream's channels are read from, in the order a
#: channel is looked for: its measured channels first, then its flow, species
#: and temperature.
SERIES_TABLES = ("measured", "streams")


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
        The parameter vector the solution was computed with (default:
        the one the solution holds; another raises ``ValueError``).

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
    params = solution_parameters(plant, solution, params)
    columns: dict = {}
    units: dict = {}
    for stream in streams:
        if stream in plant.influents:
            values, known = _influent(plant, solution, stream, channels, params)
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


def _influent(plant, solution, name: str, channels, params) -> tuple[dict, dict]:
    """An influent's ``channels`` over a solution, read at ``params``, and the
    plant's units for them: its flow, temperature and species, as saved results
    hold it.

    Raises
    ------
    KeyError
        For any other channel.
    """
    every = influent_columns(plant, solution.t_native, params)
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
        values[channel_name(channel)] = every[column] - ZERO_CELSIUS if kelvin else every[column]
    return values, plant_units(plant, [name])[0].get(name, {})


def _table_of(index: dict, stream: str, channel: str) -> str:
    """The first of :data:`SERIES_TABLES` holding ``stream``'s ``channel``, in
    its groups or by its column (results indexed before a stream named after a
    unit, such as an outlet ``tank.out``, was grouped apart from it list its
    columns under the unit). A stream the results do not hold at all is
    named as such, with the streams they hold."""
    saved: set[str] = set()
    for table in SERIES_TABLES:
        entry = index.get("tables", {}).get(table) or {}
        groups = entry.get("groups") or {}
        saved.update(groups)
        if channel in groups.get(stream, []) or f"{stream}.{channel}" in (
            entry.get("columns") or []
        ):
            return table
    if stream not in saved:
        raise KeyError(f"no stream {stream!r} in these results; they hold {sorted(saved)}")
    raise KeyError(f"{stream} has no channel {channel!r}")


def _rows_in(entry: dict, t) -> float:
    """About how many rows of a table in time lie in the window ``t``, from its
    row count and time range (rows are taken as evenly spread)."""
    rows = entry.get("rows") or 0
    span = entry.get("t")
    if t is None or not span or span[0] is None or span[1] is None or span[1] <= span[0]:
        return rows
    inside = min(t[1], span[1]) - max(t[0], span[0])
    return rows * max(inside, 0.0) / (span[1] - span[0])


def saved_table(
    read: Callable[..., dict],
    index: dict,
    streams,
    channels,
    max_rows: int | None = None,
    t=None,
) -> dict:
    """Channels of saved streams over time, as one table.

    Each channel is read from the first of :data:`SERIES_TABLES` that holds it,
    one read per table.

    Parameters
    ----------
    read : callable
        ``read(table, columns=..., every=..., t=...)``, a reader of the results
        (:meth:`SavedResults.read <aquakin.plant.saved.folder.SavedResults.read>`,
        or :func:`~aquakin.study.read_results` bound to a study).
    index : dict
        The results' index.
    streams, channels : sequence of str
        What to read: every channel of every stream.
    max_rows : int, optional
        Read only about this many rows, evenly thinned (a chart draws no more
        than it has pixels for). Default: every row.
    t : (float, float), optional
        Only the rows in this time window (ends included), in the index's
        ``time_unit``. Default: every time.

    Returns
    -------
    dict
        As :func:`solution_table` returns.

    Raises
    ------
    KeyError
        If no table holds one of the channels.
    ValueError
        If ``t`` is not a window ``(start, end)`` with ``start <= end``.
    """
    wanted: dict[str, list[str]] = {}
    for stream in streams:
        for channel in channels:
            column = f"{stream}.{channel_name(channel)}"
            wanted.setdefault(_table_of(index, stream, channel_name(channel)), []).append(column)
    table: dict = {"t": [], "columns": {}, "units": {}, "time_unit": index.get("time_unit")}
    window = time_window(t)
    for name, columns in wanted.items():
        rows = _rows_in(index["tables"][name], window)
        every = max(1, math.ceil(rows / max_rows)) if max_rows else None
        reply = read(name, columns=columns, every=every, t=window)
        table["t"] = reply["t"]
        table["columns"].update(reply["columns"])
        table["units"].update(reply.get("units") or {})
    return table


def _window(table: dict, t) -> dict:
    """``table`` cut to the rows with a time in ``t`` (ends included), as a
    read of saved results with ``t`` cuts it."""
    if t is None:
        return table
    times = np.asarray(table["t"], dtype=float)
    keep = in_window(times, t)
    columns = {name: np.asarray(v)[keep] for name, v in table["columns"].items()}
    return {**table, "t": times[keep], "columns": columns}


def _source_table(source, streams, channels, params, max_rows, t) -> dict:
    """The table of a chart's source: a solution, saved results, or a table
    either gave (taken as it is)."""
    if isinstance(source, PlantSolution):
        return _window(solution_table(source, streams, channels, params), time_window(t))
    if isinstance(source, SavedResults):
        return saved_table(source.read, source.index, streams, channels, max_rows, t)
    return source


def _common(values: list[str]) -> str:
    """The one value every entry shares, else ``""``."""
    return values[0] if values and all(v == values[0] for v in values) else ""


def stream_chart(source, streams, channels, *, params=None, max_rows: int | None = None, t=None):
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
    t : (float, float), optional
        Only the times in this window (ends included), in the solution's or
        the results' time unit. Default: every time.

    Returns
    -------
    ChartSpec

    Raises
    ------
    KeyError
        If a stream has no such channel.
    ValueError
        If ``t`` is not a window ``(start, end)`` with ``start <= end``.

    Examples
    --------
    >>> from aquakin.core.charts import to_svg
    >>> spec = stream_chart(solution, "effluent", ["SNH", "TN"])  # doctest: +SKIP
    >>> svg = to_svg(spec)  # doctest: +SKIP
    """
    streams = [streams] if isinstance(streams, str) else list(streams)
    channels = [channels] if isinstance(channels, str) else list(channels)
    table = _source_table(source, streams, channels, params, max_rows, t)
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


def comparison_chart(
    sources, stream: str, channel, *, params=None, max_rows: int | None = None, t=None
) -> ChartSpec:
    """One channel of one stream across several runs: a series per run.

    Parameters
    ----------
    sources : mapping of str to PlantSolution, SavedResults or dict
        Each run by the name its series takes (a scenario's, a study's): a
        solution in memory, saved results, or a table either gives, as
        :func:`stream_chart` takes them.
    stream : str
        The stream, in every run.
    channel : str
        Its channel, as :func:`solution_table` takes it.
    params : mapping of str to array-like, optional
        A solution's parameter vector, by its run's name (default: the plant's
        defaults for any run not named).
    max_rows : int, optional
        For saved results: read about this many rows (see :func:`saved_table`).
    t : (float, float), optional
        Only the times in this window (ends included).

    Returns
    -------
    ChartSpec
        Titled with the channel and, when every run gives the same one, its
        unit.

    Raises
    ------
    ValueError
        If there is no run, the runs' times are in different units, or ``t``
        is not a window ``(start, end)``.
    KeyError
        If a run's stream has no such channel.

    Examples
    --------
    >>> spec = comparison_chart({"base": base, "more air": aerated},
    ...                         "effluent", "SNH")  # doctest: +SKIP
    """
    if not sources:
        raise ValueError("a comparison needs at least one run")
    name = channel_name(channel)
    params = params or {}
    series, clocks = [], set()
    for label, source in sources.items():
        column = f"{stream}.{name}"
        try:
            table = _source_table(source, [stream], [channel], params.get(label), max_rows, t)
            if column not in (table.get("columns") or {}):
                raise KeyError(f"{stream} has no channel {name!r}")
        except KeyError as exc:  # say which run lacks it
            raise KeyError(f"{label}: {exc.args[0]}") from exc
        unit = (table.get("units") or {}).get(column, "")
        series.append(Series(label, table["t"], table["columns"][column], unit=unit))
        clocks.add(table.get("time_unit") or "")
    if len(clocks) > 1:
        raise ValueError(
            f"the runs' times are in different units ({', '.join(sorted(clocks))}): "
            "compare runs on one clock"
        )
    unit = _common([s.unit for s in series])
    clock = clocks.pop()
    return ChartSpec(
        series,
        x=Axis("time" if clock else "", clock, "t"),
        y=Axis(name, unit),
        kind="time",
        title=name + (f" ({unit})" if unit else ""),
        description=f"{name} of {stream}: {', '.join(sources)}",
    )


def _statistic(limit: Limit, clock: str) -> str:
    """What a limit states, in words: ``7 d mean``, ``95th percentile``, ..."""
    per = f"{limit.period:g} {clock}".rstrip() + " " if limit.period is not None else ""
    if limit.basis == "percentile":
        return f"{limit.q:g}th percentile" + (f" of the {per}means" if per else "")
    if limit.basis == "max":
        return f"{per}mean, the largest" if per else "maximum"
    return {
        "mean": f"{per}mean",
        "time_above": "fraction of the time above it",
        "load": f"{per}mean load",
    }[limit.basis]


def compliance_chart(plant, solution, limit: Limit, *, params=None, window=None) -> ChartSpec:
    """How a series met one limit: the series, the limit, the period means as
    steps and the worst period shaded.

    Every number is the one :func:`~aquakin.plant.performance.evaluate_plant`
    reports: the series and its unit from
    :func:`~aquakin.plant.performance.limit_inputs`, the periods and their means
    from :func:`~aquakin.plant.performance.limit_periods`, and the verdict
    from :func:`~aquakin.plant.performance.check_limit`.

    Parameters
    ----------
    plant : Plant
    solution : PlantSolution
    limit : Limit
    params : array-like, optional
        The parameter vector the solution was computed with (default:
        the one the solution holds; another raises ``ValueError``).
    window : (float, float), optional
        Only the times in this window, as the evaluation's ``window``.

    Returns
    -------
    ChartSpec
        The series (a load limit's as the mass flow), the period means (with a
        period), the limit as a reference line and the worst period as a span;
        its description states the statistic, its value, the limit and whether
        it was met.

    Raises
    ------
    ValueError, KeyError
        As :func:`~aquakin.plant.performance.limit_inputs` raises them.

    Examples
    --------
    >>> from aquakin.plant import Limit
    >>> spec = compliance_chart(plant, solution,
    ...                         Limit("effluent", "TN", 10.0, period=7.0))  # doctest: +SKIP
    """
    plant = solved_plant(plant, solution)
    params = solution_parameters(plant, solution, params)
    t, Q, values, unit, scale = limit_inputs(plant, solution, params, limit, window)
    return limit_chart(t, Q, values, unit, scale, limit, clock=solution.time_unit or "")


def limit_chart(t, Q, values, unit: str, load_scale: float, limit: Limit, clock: str = ""):
    """:func:`compliance_chart` of the series a limit judges.

    Parameters
    ----------
    t, Q, values, unit, load_scale
        As :func:`~aquakin.plant.performance.limit_inputs` (or
        :func:`~aquakin.plant.performance.streams_limit_inputs`) returns them.
    limit : Limit
    clock : str
        The unit of ``t``.

    Returns
    -------
    ChartSpec
        As :func:`compliance_chart` returns it.
    """
    scale = load_scale
    result = check_limit(t, Q, values, limit, unit, load_scale=scale)
    periods = limit_periods(t, Q, values, limit, load_scale=scale)
    name = channel_name(limit.channel)
    label = f"{name} load" if limit.basis == "load" else name
    series = [Series(label, t, periods.series, unit=unit)]
    spans = []
    period = limit.period
    if period is not None and limit.basis != "time_above" and not periods.whole:
        xs = [float(x) for edge in periods.bounds for x in edge]
        ys = [m for m in periods.means for _ in range(2)]
        series.append(Series("period means", xs, ys, unit=unit))
        if result.worst_start is not None:
            spans.append(Span(result.worst_start, result.worst_start + period, "worst period"))
    if result.value is None:
        verdict, value = "no discharge", "nothing discharged"
    elif negative_mean(periods, limit) is not None:
        verdict = "not counted as met: the concentration is negative"
        value = f"{result.value:.4g} {result.unit}".rstrip()
    else:
        verdict = "met" if result.passed else "exceeded"
        value = f"{result.value:.4g} {result.unit}".rstrip()
    bound = limit.allowed if limit.basis == "time_above" else limit.max
    return ChartSpec(
        series,
        x=Axis("time" if clock else "", clock, "t"),
        y=Axis(label, unit),
        kind="time",
        title=f"{label} of {limit.stream}" + (f" ({unit})" if unit else ""),
        description=f"{_statistic(limit, clock)}: {value} against {bound:g}, {verdict}",
        # Nothing discharged was judged against the limit, so it is not drawn.
        references=() if result.value is None else [Reference(limit.max, "limit")],
        spans=spans,
    )
