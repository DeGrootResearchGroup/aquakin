"""A study's charts, built from its results for every front end.

:func:`chart_specs` builds what a study charts: a run in time's channels of one
stream (:func:`~aquakin.plant.charts.stream_chart`, a chart per channel), a
calibration's fit against its data per channel, a profile, a posterior's
histogram per parameter, how an evaluation's simulation met each limit, and a
scenarios study's channel of a stream across its runs in time or a sweep's
figures against its swept parameter (:func:`sweep_chart`). :func:`study_charts`
draws them as SVG for the editor,
which draws nothing itself; the assistant's ``chart`` tool draws them as PNG.
:func:`series_chart` puts channels of several streams of a run in time on one
chart, over a time window, :func:`scenarios_charts` a stream's channels
across a scenarios study's runs over one, and :func:`study_comparison` one
channel of one stream across several studies.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

from aquakin.core.charts import Axis, ChartSpec, Reference, Series, to_svg
from aquakin.integrate.calibration.noise import PROFILE_RISE_95
from aquakin.integrate.charts import fit_chart, histogram_chart, profile_chart
from aquakin.plant.charts import (
    SERIES_TABLES,
    comparison_chart,
    limit_chart,
    saved_table,
    stream_chart,
)
from aquakin.plant.measures import channel_name
from aquakin.plant.saved.index import DATA_TABLE
from aquakin.study.common import RESULTS, StudyError
from aquakin.study.evaluation import limits_of, saved_simulation
from aquakin.study.form import study_results
from aquakin.study.query import read_results
from aquakin.study.scenarios import scenario_comparison, scenario_record
from aquakin.study.simulate import study_plant
from aquakin.study.study import _folder, _fresh_source, load_study

__all__ = [
    "CHARTED",
    "chart_specs",
    "scenarios_charts",
    "series_chart",
    "study_charts",
    "study_comparison",
    "sweep_chart",
]

#: A profile's threshold when its summary does not record one: the rise of the
#: loss that bounds a 95 % interval of one parameter (half the chi-square 3.84).
_PROFILE_THRESHOLD = PROFILE_RISE_95


def _series_table(path, index: dict, streams, channels, t=None, scenario=None) -> dict:
    """The channels of ``streams`` over time (of the run ``scenario`` of a
    scenarios study, when given). Every row is read: a chart's maximum, last
    value and count above a limit are stated from them, and the renderer thins
    what it draws.

    Raises
    ------
    StudyError
        If the results hold no series in time (a steady state).
    """
    tables = index.get("tables") or {}
    if not any(name in tables for name in SERIES_TABLES):
        raise StudyError(
            "these results hold no series in time (a steady state): read its values "
            "with study_results"
        )
    read = partial(read_results, path, scenario=scenario)
    return saved_table(read, index, streams, channels, t=t)


def _simulate(path, index: dict, stream, channels) -> list[tuple[str, ChartSpec]]:
    """A chart per channel of ``stream``, read in one pass per table."""
    if stream is None or not channels:
        raise StudyError("a simulation's charts need a stream and its channels")
    table = _series_table(path, index, [stream], channels)
    return [(c, stream_chart(table, stream, c)) for c in channels]


def _calibrate(path, index: dict, stream, channels) -> list[tuple[str, ChartSpec]]:
    """A chart per fitted channel: the fit and, where there is a data table,
    the data. Both are read whole: they are as long as the data a person
    measured. Results from before a calibration saved its fitted channels
    have none."""
    tables = index["tables"]
    if "fitted" not in tables:
        return []
    fitted = read_results(path, "fitted")
    data = read_results(path, DATA_TABLE) if DATA_TABLE in tables else {}
    charts = []
    for group, names in (tables["fitted"].get("groups") or {}).items():
        for channel in names:
            column = f"{group}.{channel}"
            observed = (data.get("columns") or {}).get(column)
            spec = fit_chart(
                group,
                channel,
                (fitted["t"], fitted["columns"][column]),
                None if observed is None else (data.get("t") or [], observed),
                unit=(fitted.get("units") or {}).get(column) or "",
                clock=fitted.get("time_unit") or "",
            )
            charts.append((column, spec))
    return charts


def _profile(path, index: dict, stream, channels) -> list[tuple[str, ChartSpec]]:
    """The profile's rise against its threshold, when the table holds it."""
    results = study_results(path)
    table = results.get("table") or {}
    summary = results.get("summary") or {}
    parameter = summary.get("parameter")
    if not (isinstance(parameter, str) and parameter in table):
        return []
    threshold = summary.get("delta", _PROFILE_THRESHOLD)
    spec = profile_chart(parameter, table[parameter], table.get("delta_loss") or [], threshold)
    return [(parameter, spec)]


def _posterior(path, index: dict, stream, channels) -> list[tuple[str, ChartSpec]]:
    """A histogram of each parameter's draws."""
    results = study_results(path)
    return [
        (name, histogram_chart(name, h["edges"], h["counts"]))
        for name, h in (results.get("histograms") or {}).items()
    ]


def _evaluate(path, index: dict, stream, channels) -> list[tuple[str, ChartSpec]]:
    """A chart per limit of the evaluation, on its simulation rebuilt as the run
    rebuilt it. None for a steady state (one time), or while the simulation is
    not fresh or is running: its plant may no longer be the one evaluated."""
    folder = _folder(path)
    study = load_study(folder)
    try:
        sim_folder, sim_study = _fresh_source(folder, study)
    except StudyError:
        return []
    if sim_study.time is None or not study.limits:
        return []
    saved = saved_simulation(
        study_plant(sim_folder, sim_study),
        sim_folder / RESULTS,
        sim_study,
        study.simulation,
        "its limits are charted",
    )
    clock = saved.time_unit or saved.plant.time_unit or ""

    def chart(limit):
        t, Q, values, unit, scale = saved.limit_inputs(limit, study.window)
        return limit_chart(t, Q, values, unit, scale, limit, clock=clock)

    return [
        (f"limit {i}: {limit.stream}.{channel_name(limit.channel)}", chart(limit))
        for i, limit in enumerate(limits_of(study), 1)
    ]


def _scenarios(path, index: dict, stream, channels) -> list[tuple[str, ChartSpec]]:
    """With a stream, a chart per channel of it across the runs in time; without
    one, a sweep's figures against its swept parameter (a scenarios study with
    named scenarios has none: its figures are a table)."""
    study = load_study(path)
    out = _folder(path) / RESULTS
    if stream is not None:
        return scenarios_charts(path, stream, channels)
    if not study.sweep:
        return []
    rows, units = scenario_comparison(out)
    swept = list(study.sweep)
    figures = channels or _swept_figures(rows, swept)
    limits = {f"limit_{i}": limit.bound for i, limit in enumerate(limits_of(study), 1)}
    return [(f, sweep_chart(rows, swept, f, units.get(f, ""), limits.get(f))) for f in figures]


def _swept_figures(rows: dict, swept: list[str]) -> list[str]:
    """A sweep's charted figures when none are named: each effluent mean and
    each limit's value."""
    columns = list(dict.fromkeys(c for row in rows.values() for c in row))
    return [
        c
        for c in columns
        if (c.startswith("effluent.") and not c.endswith(".load"))
        or (c.startswith("limit_") and "." not in c)
    ]


def sweep_chart(rows: dict, swept: list[str], figure: str, unit: str = "", limit=None) -> ChartSpec:
    """One figure of a sweep against its first swept parameter, a series per
    value of the second when there is one.

    Parameters
    ----------
    rows : dict of str to dict
        Each run's comparison row (``{name: {column: value}}``, as
        :func:`~aquakin.study.scenarios.scenario_comparison` reads them): the
        swept parameters' values and the figures, ``None`` where a run has none
        (a failed run, not drawn).
    swept : list of str
        The swept parameters, one or two.
    figure : str
        The figure charted, a column of the rows.
    unit : str, optional
        The figure's unit.
    limit : float, optional
        A limit's value, drawn as a line (for a ``limit_<i>`` figure).

    Returns
    -------
    ChartSpec
        An ``xy`` chart, each series' points in order of the swept value.

    Raises
    ------
    KeyError
        If no run has the figure, naming the figures there are.
    """
    columns = list(dict.fromkeys(c for row in rows.values() for c in row))
    if figure not in columns:
        figures = [c for c in columns if c not in swept]
        raise KeyError(f"the sweep has no figure {figure!r}: its figures are {', '.join(figures)}")
    x, by = swept[0], swept[1] if len(swept) > 1 else None
    groups: dict = {}
    for row in rows.values():
        groups.setdefault(None if by is None else row[by], []).append((row[x], row.get(figure)))
    series = [
        Series(
            figure if key is None else f"{by} = {key:g}",
            *zip(*sorted(points, key=lambda p: p[0]), strict=True),
            unit=unit,
        )
        for key, points in groups.items()
    ]
    return ChartSpec(
        series,
        x=Axis(x),
        y=Axis(figure, unit),
        kind="xy",
        title=figure + (f" ({unit})" if unit else ""),
        description=f"{figure} against {x}" + (f", by {by}" if by else ""),
        references=[] if limit is None else [Reference(limit, "limit")],
    )


def _none(path, index: dict, stream, channels) -> list[tuple[str, ChartSpec]]:
    """A kind whose results are tables only."""
    return []


#: Each kind's charts, ``(path, results index, stream, channels) -> [(what, spec)]``;
#: one per entry of :data:`~aquakin.study.study.KINDS`, like the other registries.
CHARTED = {
    "simulate": _simulate,
    "fisher": _none,
    "calibrate": _calibrate,
    "profile": _profile,
    "rank": _none,
    "posterior": _posterior,
    "design": _none,
    "evaluate": _evaluate,
    "scenarios": _scenarios,
}


def scenarios_charts(path, stream: str, channels, t=None) -> list[tuple[str, ChartSpec]]:
    """A chart per channel of one stream across a scenarios study's runs in
    time, a line per run that finished.

    Parameters
    ----------
    path : str or pathlib.Path
        The folder of a ``scenarios`` study run in time.
    stream : str
        The stream (a name or ``"unit.port"``), read from every run.
    channels : sequence of str
        Its channels, a chart each.
    t : (float, float), optional
        Only the times in this window, in the results' ``time_unit``.

    Returns
    -------
    list of (str, ChartSpec)
        Each channel and its chart.

    Raises
    ------
    StudyError
        If no channel is given, the study is not a scenarios study or has no
        results, or its runs are steady states.
    KeyError
        If the stream has no such channel.
    """
    channels = list(channels or [])
    if not channels:
        raise StudyError("a chart of a stream across the scenarios needs its channels")
    if read_results(path)["kind"] != "scenarios":
        raise StudyError("only a scenarios study has runs to chart across")
    out = _folder(path) / RESULTS
    finished = [n for n, run in scenario_record(out).items() if run.get("outcome") == "finished"]
    tables = {
        name: _series_table(path, read_results(path, scenario=name), [stream], channels, t, name)
        for name in finished
    }
    return [(c, comparison_chart(tables, stream, c)) for c in channels]


def chart_specs(path, stream: str | None = None, channels=None) -> list[tuple[str, ChartSpec]]:
    """A study's charts, built from its results.

    Parameters
    ----------
    path : str or pathlib.Path
        The study folder.
    stream : str, optional
        A run in time's stream (required for a ``simulate`` study; for a
        ``scenarios`` study run in time, its channels across the runs; ignored
        by the others).
    channels : sequence of str, optional
        Its channels, a chart each (required with a stream). For a sweep given
        no stream, the figures of its comparison charted against the swept
        parameter (default: each effluent mean and each limit's value).

    Returns
    -------
    list of (str, ChartSpec)
        What each chart shows (a channel, a ``<group>.<channel>`` column, a
        parameter or a sweep's figure) and the chart. A kind whose results are
        tables, and a scenarios study of named scenarios given no stream, give
        none.

    Raises
    ------
    StudyError
        If the study has no results, has a kind with no charts registered, or
        is a simulation (or scenarios) that is a steady state or is asked for
        no stream or channels.
    KeyError
        If the stream has no such channel, or a sweep no such figure.
    """
    index = read_results(path)
    try:
        charts = CHARTED[index["kind"]]
    except KeyError:
        raise StudyError(f"no charts for a {index['kind']!r} study") from None
    return charts(path, index, stream, list(channels or []))


def study_charts(path, stream: str | None = None, channels=None) -> list[dict]:
    """A study's charts as SVG, for a front end to show as they are.

    Takes what :func:`chart_specs` takes and draws each of its charts with
    :func:`~aquakin.core.charts.to_svg`.

    Returns
    -------
    list of dict
        ``[{"channel", "svg"}]``: what each chart shows and its ``<svg>``
        element.

    Raises
    ------
    StudyError, KeyError
        As :func:`chart_specs` raises them.

    Examples
    --------
    >>> study_charts("project/studies/week", "effluent", ["TN", "SNH"])  # doctest: +SKIP
    """
    return [{"channel": c, "svg": to_svg(spec)} for c, spec in chart_specs(path, stream, channels)]


def _simulation_index(path) -> dict:
    """A run in time's results index.

    Raises
    ------
    StudyError
        If the study has no results or is not a simulation.
    """
    index = read_results(path)
    if index["kind"] != "simulate":
        raise StudyError(
            f"a {index['kind']} study has no streams in time; its own charts take no streams"
        )
    return index


def _names(paths: list[Path]) -> list[str]:
    """Each study's name in a comparison: its folder's, preceded by as many of
    its project's folders as it takes to tell the studies apart (the
    ``studies`` folder between them left out)."""
    for depth in range(max(len(p.parts) for p in paths)):
        names = [
            "/".join([*p.parent.parent.parts[len(p.parent.parent.parts) - depth :], p.name])
            for p in paths
        ]
        if len(set(names)) == len(names):
            return names
    return [str(p) for p in paths]


def study_comparison(paths, stream: str, channel: str, t=None) -> ChartSpec:
    """One channel of one stream across several runs in time: a series per study.

    Parameters
    ----------
    paths : sequence of str or pathlib.Path
        The folders of ``simulate`` studies run in time (of one project, or of
        several), each series named after its study.
    stream : str
        The stream, in every study.
    channel : str
        Its channel (see :func:`~aquakin.plant.charts.stream_chart`).
    t : (float, float), optional
        Only the times in this window, in the results' ``time_unit``.

    Returns
    -------
    ChartSpec

    Raises
    ------
    StudyError
        If a study has no results, or they hold no series in time.
    ValueError
        If there is no study, a study is named twice, or the studies' times
        are in different units.
    KeyError
        If a study's stream has no such channel.

    Examples
    --------
    >>> study_comparison(["project/studies/base", "project/studies/aerated"],
    ...                  "effluent", "TN")  # doctest: +SKIP
    """
    folders = [Path(p).resolve() for p in paths]
    if not folders:
        raise ValueError("no study to compare: give one or more study folders")
    if len(set(folders)) < len(folders):
        raise ValueError("a study is named twice: compare each study once")
    tables = {
        name: _series_table(p, _simulation_index(p), [stream], [channel], t)
        for name, p in zip(_names(folders), folders, strict=True)
    }
    return comparison_chart(tables, stream, channel)


def series_chart(path, streams, channels, t=None) -> ChartSpec:
    """One chart of channels of one or more streams of a run in time.

    Parameters
    ----------
    path : str or pathlib.Path
        The folder of a ``simulate`` study run in time.
    streams, channels : str or sequence of str
        Every channel of every stream is a series (see
        :func:`~aquakin.plant.charts.stream_chart`).
    t : (float, float), optional
        Only the times in this window, in the results' ``time_unit``.

    Returns
    -------
    ChartSpec

    Raises
    ------
    StudyError
        If the study has no results, or they hold no series in time (another
        kind, or a steady state).
    KeyError
        If a stream has no such channel.
    """
    streams = [streams] if isinstance(streams, str) else list(streams)
    channels = [channels] if isinstance(channels, str) else list(channels)
    index = _simulation_index(path)
    return stream_chart(_series_table(path, index, streams, channels, t), streams, channels)
