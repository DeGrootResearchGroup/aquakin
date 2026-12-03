"""A study's charts, drawn as SVG for a front end that cannot draw them itself.

:func:`study_charts` is what the editor shows: a run in time's channels of one
stream (:func:`~aquakin.plant.charts.stream_chart`, a chart per channel), a
calibration's fit against its data per channel, a profile, and a posterior's
histogram per parameter. Every chart is built here from the study's results
and drawn by :func:`~aquakin.core.charts.to_svg`, so the editor draws nothing.
"""

from __future__ import annotations

from functools import partial

from aquakin.core.charts import to_svg
from aquakin.core.charts.svg import MAX_POINTS
from aquakin.integrate.calibration.charts import fit_chart, histogram_chart, profile_chart
from aquakin.plant.charts import saved_table, stream_chart
from aquakin.plant.saved.index import DATA_TABLE
from aquakin.study.common import StudyError
from aquakin.study.form import study_results
from aquakin.study.query import read_results

__all__ = ["CHARTED", "study_charts"]

#: A profile's threshold when its summary does not record one: the rise of the
#: loss that bounds a 95 % interval of one parameter (half the chi-square 3.84).
_PROFILE_THRESHOLD = 1.92


def _simulate(path, index: dict, stream, channels) -> list[dict]:
    """A chart per channel of ``stream``, each read thinned to what a chart draws."""
    if stream is None or not channels:
        raise StudyError("a simulation's charts need a stream and its channels")
    read = partial(read_results, path)
    table = saved_table(read, index, [stream], channels, max_rows=MAX_POINTS)
    return [{"channel": c, "svg": to_svg(stream_chart(table, stream, c))} for c in channels]


def _calibrate(path, index: dict, stream, channels) -> list[dict]:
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
            charts.append({"channel": column, "svg": to_svg(spec)})
    return charts


def _profile(path, index: dict, stream, channels) -> list[dict]:
    """The profile's rise against its threshold, when the table holds it."""
    results = study_results(path)
    table = results.get("table") or {}
    summary = results.get("summary") or {}
    parameter = summary.get("parameter")
    if not (isinstance(parameter, str) and parameter in table):
        return []
    threshold = summary.get("delta", _PROFILE_THRESHOLD)
    spec = profile_chart(parameter, table[parameter], table.get("delta_loss") or [], threshold)
    return [{"channel": parameter, "svg": to_svg(spec)}]


def _posterior(path, index: dict, stream, channels) -> list[dict]:
    """A histogram of each parameter's draws."""
    results = study_results(path)
    return [
        {"channel": name, "svg": to_svg(histogram_chart(name, h["edges"], h["counts"]))}
        for name, h in (results.get("histograms") or {}).items()
    ]


def _none(path, index: dict, stream, channels) -> list[dict]:
    """A kind whose results are tables only."""
    return []


#: Each kind's charts, ``(path, results index, stream, channels) -> charts``;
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


def study_charts(path, stream: str | None = None, channels=None) -> list[dict]:
    """A study's charts as SVG, for a front end to show as they are.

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
    list of dict
        ``[{"channel", "svg"}]``: what each chart shows (a channel, a
        ``<group>.<channel>`` column or a parameter) and its ``<svg>`` element.
        A kind whose results are tables gives none.

    Raises
    ------
    StudyError
        If the study has no results, has a kind with no charts registered, or
        is a simulation asked for no stream or channels.
    KeyError
        If the stream has no such channel.

    Examples
    --------
    >>> study_charts("project/studies/week", "effluent", ["TN", "SNH"])  # doctest: +SKIP
    """
    index = read_results(path)
    try:
        charts = CHARTED[index["kind"]]
    except KeyError:
        raise StudyError(f"no charts for a {index['kind']!r} study") from None
    return charts(path, index, stream, list(channels or []))
