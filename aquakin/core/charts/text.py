"""A chart in words: what :func:`summarize` says about a
:class:`~aquakin.core.charts.ChartSpec` beside its picture, for a reader (an AI
assistant, a log) that wants the numbers the picture shows."""

from __future__ import annotations

from aquakin.core.charts.spec import Axis, ChartSpec
from aquakin.core.charts.svg import fmt

__all__ = ["summarize"]


def _with_unit(value: float, unit: str) -> str:
    return f"{fmt(value)} {unit}".rstrip()


def _axis(axis: Axis) -> str:
    return f"{axis.label} ({axis.unit})" if axis.label and axis.unit else axis.label or axis.unit


def summarize(spec: ChartSpec) -> str:
    """What a chart shows, in a few lines of text.

    Its title and description, the range of x, each series' smallest, largest
    and last value with its unit, each reference line with how many points of
    each series lie above it, and each shaded span.

    Parameters
    ----------
    spec : ChartSpec

    Returns
    -------
    str
        One line per item; a series with no finite point says so.

    Examples
    --------
    >>> from aquakin.core.charts import Axis, ChartSpec, Reference, Series
    >>> print(summarize(ChartSpec([Series("TN", [0, 1, 2], [9, 14, 11], unit="g/m³")],
    ...     x=Axis("time", "d"), title="TN", references=[Reference(12, "limit")])))
    TN
    time (d) from 0 to 2.000
    TN: min 9.000 g/m³, max 14.00 g/m³, last 11.00 g/m³
    limit 12.00: TN above it at 1 of 3 points
    """
    lines = [line for line in (spec.title, spec.description) if line]
    xs = [p[0] for s in spec.series for p in s.points]
    if xs:
        lines.append(f"{_axis(spec.x) or 'x'} from {fmt(min(xs))} to {fmt(max(xs))}")
    for s in spec.series:
        ys = [p[1] for p in s.points]
        if not ys:
            lines.append(f"{s.label}: no finite values")
            continue
        lines.append(
            f"{s.label}: min {_with_unit(min(ys), s.unit)}, max {_with_unit(max(ys), s.unit)}, "
            f"last {_with_unit(ys[-1], s.unit)}"
        )
    for ref in spec.references:
        above = [
            f"{s.label} above it at {sum(p[1] > ref.value for p in s.points)} of {len(s.points)} points"
            for s in spec.series
            if s.points
        ]
        lines.append(f"{ref.label or 'reference'} {fmt(ref.value)}: " + "; ".join(above))
    for span in spec.spans:
        lines.append(f"{span.label or 'span'}: {fmt(span.start)} to {fmt(span.end)}")
    return "\n".join(lines)
