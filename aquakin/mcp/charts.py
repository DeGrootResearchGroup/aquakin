"""The assistant's ``chart`` tool: a study's charts as pictures it can see.

The charts are the ones the editor shows, built by :mod:`aquakin.study.charts`;
here they are drawn as PNG (:func:`~aquakin.core.charts.to_png`, the ``mcp``
extra brings matplotlib) or, without matplotlib, as SVG text, each with
:func:`~aquakin.core.charts.summarize`'s numbers beside it. The tool returns a
:class:`Picture`, which :func:`aquakin.mcp.server.build_server` turns into the
protocol's image content, so this module needs no ``mcp``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from aquakin.core.charts import ChartSpec, Reference, summarize, to_svg

__all__ = ["MAX_CHARTS", "Picture", "chart", "compare"]

#: The most charts one call draws: each picture costs the conversation about as
#: much as a long answer.
MAX_CHARTS = 6


@dataclass(frozen=True)
class Picture:
    """What the ``chart`` tool answers: its text and its pictures.

    Attributes
    ----------
    summary : str
        What the charts show, in words.
    png : tuple of bytes
        Each chart as a PNG file.
    svg : tuple of str
        Each chart as an ``<svg>`` element, when matplotlib is not installed.
    """

    summary: str
    png: tuple = ()
    svg: tuple = ()


def _drawn(specs: list[ChartSpec]) -> tuple[tuple, tuple]:
    """The charts as PNG, or as SVG when matplotlib is not installed."""
    try:
        from aquakin.core.charts import to_png

        return tuple(to_png(s) for s in specs), ()
    except ImportError:
        return (), tuple(to_svg(s) for s in specs)


def _with_limit(spec: ChartSpec, limit) -> ChartSpec:
    """``spec`` with a permit limit drawn, when one is given."""
    if limit is None:
        return spec
    return replace(spec, references=[Reference(float(limit), "limit")])


def _picture(specs: list[ChartSpec], notes: list[str]) -> Picture:
    """The charts drawn, with their summaries and ``notes`` as the text."""
    png, svg = _drawn(specs)
    summary = "\n\n".join([*(summarize(s) for s in specs), *notes])
    if svg:
        summary += "\n\n(matplotlib is not installed, so the charts are SVG text.)"
    return Picture(summary, png, svg)


def _at_most(named: list, how: str = "with which") -> tuple[list, list[str]]:
    """The first :data:`MAX_CHARTS` charts, and a note naming the rest and
    ``how`` to ask for them."""
    if len(named) <= MAX_CHARTS:
        return [s for _, s in named], []
    left = [n for n, _ in named[MAX_CHARTS:]]
    note = f"Not drawn (ask for them {how}): {', '.join(left)}."
    return [s for _, s in named[:MAX_CHARTS]], [note]


def _specs(path, streams, channels, t, limit, which) -> tuple[list, list[str]]:
    """The charts asked for, and the notes on what was left out."""
    from aquakin.study import load_study
    from aquakin.study.charts import chart_specs, scenarios_charts, series_chart

    scenarios = load_study(path).kind == "scenarios"
    if streams or channels or t is not None or limit is not None:
        if not (streams and channels):
            raise ValueError("give streams and channels together (t and limit go with them)")
        window = None if t is None else tuple(t)
        if not scenarios:
            return [_with_limit(series_chart(path, streams, channels, window), limit)], []
        if len(streams) != 1:
            raise ValueError("a scenarios study charts one stream across its runs: give one")
        named = scenarios_charts(path, streams[0], channels, window)
        specs, notes = _at_most(named, "in another call")
        return [_with_limit(s, limit) for s in specs], notes
    if scenarios:
        return _at_most(chart_specs(path, None, which))
    named = chart_specs(path)
    if which is not None:
        unknown = [w for w in which if w not in dict(named)]
        if unknown:
            raise ValueError(f"no chart {unknown}: this study charts {[n for n, _ in named]}")
        named = [(n, s) for n, s in named if n in which]
    return _at_most(named)


def chart(
    path: str,
    streams: list[str] | None = None,
    channels: list[str] | None = None,
    t: list[float] | None = None,
    limit: float | None = None,
    which: list[str] | None = None,
) -> Picture:
    """Draw a study's results as charts you can see, each with its numbers in
    words (each series' smallest, largest and last value, and how often it
    exceeds a limit).

    For a simulation in time, give ``streams`` and ``channels``: one chart with
    a line for every channel of every stream (study_results' ``index`` lists
    them), optionally over a time window ``t`` and with a permit ``limit``
    drawn. For a scenarios study run in time, give one stream and its
    ``channels``: a chart per channel, a line per run (study_results'
    ``run_index`` lists a run's streams). For a calibration, profile, posterior
    or evaluation, give none of them: its own charts are drawn (the fit against
    the data per channel, the profile, each parameter's histogram, how the
    simulation met each limit with its period means and worst period); for a
    sweep, its figures against the swept parameter (each effluent mean and
    limit by default; ``which`` names others of its ``comparison``). At most
    six are drawn; ``which`` picks them by name. A steady state and the other
    kinds have tables, not charts (an evaluation's figures and named
    scenarios' comparison too: study_results).

    Parameters
    ----------
    path : str
        The study folder.
    streams : list of str, optional
        A simulation's streams (names or ``"unit.port"``), on one chart; for a
        scenarios study, one stream.
    channels : list of str, optional
        Their channels: species, ``Q``, ``T`` (°C), the measurements (``TN``,
        ``COD``, ``TSS``, ...) the run saved. Channels in different units share
        the chart but its axis then carries no unit.
    t : list of float, optional
        ``[start, end]``: only this time window, in the results' ``time_unit``.
    limit : float, optional
        A horizontal line at this value, in the channels' unit (a permit limit).
    which : list of str, optional
        For an analysis study: the charts to draw, by the names its charts are
        listed under (a ``"<stream>.<channel>"`` column, or a parameter); for a
        sweep, the figures of its comparison to chart.

    Returns
    -------
    Picture
        The summary as text, then each chart as an image (as SVG text when
        matplotlib is not installed).
    """
    specs, notes = _specs(path, streams, channels, t, limit, which)
    if not specs:
        return Picture(
            "This study's results are tables, with no charts: read them with study_results."
        )
    return _picture(specs, notes)


def compare(
    paths: list[str],
    stream: str,
    channel: str,
    t: list[float] | None = None,
    limit: float | None = None,
) -> Picture:
    """Compare one channel of one stream across several simulation studies in
    time (of one plant, or of several projects): one chart, a line per study,
    with each study's numbers in words. The runs of one scenarios study are
    charted by chart instead.

    Parameters
    ----------
    paths : list of str
        The study folders, each a simulation run in time; each line is named
        after its study.
    stream : str
        The stream (a name or ``"unit.port"``), in every study.
    channel : str
        Its channel: a species, ``Q``, ``T`` (°C) or a measurement (``TN``,
        ``COD``, ...) every run saved.
    t : list of float, optional
        ``[start, end]``: only this time window, in the results' ``time_unit``.
    limit : float, optional
        A horizontal line at this value, in the channel's unit (a permit limit).

    Returns
    -------
    Picture
        The summary as text, then the chart as an image (as SVG text when
        matplotlib is not installed).
    """
    from aquakin.study.charts import study_comparison

    spec = study_comparison(paths, stream, channel, None if t is None else tuple(t))
    return _picture([_with_limit(spec, limit)], [])
