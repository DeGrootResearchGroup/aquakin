"""A study's charts, built from its results for every front end.

:func:`chart_specs` builds what a study charts: a run in time's channels of one
stream (:func:`~aquakin.plant.charts.stream_chart`, a chart per channel), a
calibration's fit against its data per channel, a profile, and a posterior's
histogram per parameter. :func:`study_charts` draws them as SVG for the editor,
which draws nothing itself; the assistant's ``chart`` tool draws them as PNG.
:func:`series_chart` puts channels of several streams of a run in time on one
chart, over a time window.
"""

from __future__ import annotations

from functools import partial

from aquakin.core.charts import ChartSpec, to_svg
from aquakin.core.charts.svg import MAX_POINTS
from aquakin.integrate.charts import fit_chart, histogram_chart, profile_chart
from aquakin.plant.charts import SERIES_TABLES, saved_table, stream_chart
from aquakin.plant.saved.index import DATA_TABLE
from aquakin.study.common import StudyError
from aquakin.study.form import study_results
from aquakin.study.query import read_results

__all__ = ["CHARTED", "chart_specs", "series_chart", "study_charts"]

#: A profile's threshold when its summary does not record one: the rise of the
#: loss that bounds a 95 % interval of one parameter (half the chi-square 3.84).
_PROFILE_THRESHOLD = 1.92


def _series_table(path, index: dict, streams, channels, t=None) -> dict:
    """The channels of ``streams`` over time, thinned to what a chart draws.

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
    read = partial(read_results, path)
    return saved_table(read, index, streams, channels, max_rows=MAX_POINTS, t=t)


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
}


def chart_specs(path, stream: str | None = None, channels=None) -> list[tuple[str, ChartSpec]]:
    """A study's charts, built from its results.

    Parameters
    ----------
    path : str or pathlib.Path
        The study folder.
    stream : str, optional
        A run in time's stream (required for a ``simulate`` study, ignored by
        the others).
    channels : sequence of str, optional
        Its channels, a chart each (required for a ``simulate`` study).

    Returns
    -------
    list of (str, ChartSpec)
        What each chart shows (a channel, a ``<group>.<channel>`` column or a
        parameter) and the chart. A kind whose results are tables gives none.

    Raises
    ------
    StudyError
        If the study has no results, has a kind with no charts registered, or
        is a simulation that is a steady state or is asked for no stream or
        channels.
    KeyError
        If the stream has no such channel.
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
    index = read_results(path)
    if index["kind"] != "simulate":
        raise StudyError(
            f"a {index['kind']} study has no streams in time; its own charts take no streams"
        )
    return stream_chart(_series_table(path, index, streams, channels, t), streams, channels)
