"""Charts of a calibration's results: a fit against its data, a likelihood
profile, and the histogram of a parameter's posterior draws.

Each builder takes plain values (as a saved study gives them) and returns a
:class:`~aquakin.core.charts.ChartSpec`; draw it with
:func:`~aquakin.core.charts.to_svg` or :func:`~aquakin.core.charts.draw`.
"""

from __future__ import annotations

import itertools

from aquakin.core.charts import Axis, ChartSpec, Reference, Series

__all__ = ["fit_chart", "histogram_chart", "profile_chart"]


def _paired(x, y) -> tuple[list, list]:
    """``x`` and ``y`` cut to the shorter: the pairs there are."""
    x, y = list(x), list(y)
    n = min(len(x), len(y))
    return x[:n], y[:n]


def fit_chart(
    group: str, channel: str, fit, data=None, *, unit: str = "", clock: str = ""
) -> ChartSpec:
    """One fitted channel over time: the fit as a line, its data as points.

    Parameters
    ----------
    group : str
        What the channel was measured on: a plant stream, or a reactor
        study's experiment.
    channel : str
        The channel.
    fit : (times, values)
        The fitted model at its times.
    data : (times, values), optional
        The observations; ``None`` (no data table) draws the fit alone.
    unit, clock : str, optional
        The units of the channel and of the times, on the axes; ``""`` when not
        known.

    Returns
    -------
    ChartSpec
        A legend names the fit and the data when both have a point.
    """
    series = [Series("fit", *_paired(*fit))]
    if data is not None:
        series.append(Series("data", *_paired(*data), mark="points"))
    return ChartSpec(
        series,
        x=Axis("time", clock, "t"),
        y=Axis(channel, unit) if unit else Axis(),
        kind="time",
        title=f"{group} {channel}" + (f" ({unit})" if unit else ""),
        description=f"{channel} of {group}: data and fit",
    )


def profile_chart(parameter: str, grid, rise, threshold: float | None) -> ChartSpec:
    """A likelihood profile: the rise of the loss from its best over the grid
    of one parameter, with the threshold that bounds its interval.

    Parameters
    ----------
    parameter : str
        The profiled parameter.
    grid, rise : sequence of float
        The parameter's values and the loss's rise from the best at each (as
        many pairs as the shorter holds).
    threshold : float or None
        The rise that bounds the confidence interval; ``None`` draws none (the data
        leave no estimate of the noise).

    Returns
    -------
    ChartSpec
    """
    return ChartSpec(
        [Series("rise", *_paired(grid, rise))],
        x=Axis(parameter),
        kind="xy",
        title=f"Profile of {parameter}",
        description=f"likelihood profile of {parameter}",
        references=[] if threshold is None else [Reference(threshold, "threshold")],
    )


def histogram_chart(parameter: str, edges, counts) -> ChartSpec:
    """A histogram of a parameter's posterior draws, as a line through the
    counts at the bins' centres.

    Parameters
    ----------
    parameter : str
    edges : sequence of float
        The bins' edges, one more than ``counts``.
    counts : sequence of int
        The draws in each bin.

    Returns
    -------
    ChartSpec
    """
    edges = list(edges)
    centres = [(a + b) / 2 for a, b in itertools.pairwise(edges)]
    return ChartSpec(
        [Series("draws", centres, counts)],
        x=Axis(parameter),
        kind="xy",
        title=f"Posterior of {parameter}",
        description=f"histogram of the draws of {parameter}",
    )
