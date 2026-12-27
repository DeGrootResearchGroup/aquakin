"""Drawing a :class:`~aquakin.core.charts.ChartSpec` as SVG, in pure Python.

The SVG carries classes, not colours: the page showing it styles them
(``ak-chart-title``, ``-axis``, ``-grid``, ``-line``, ``-dot``, ``-ref``,
``-span``, and ``-c<i>`` for a series drawn in the palette's ``i``-th colour
other than its mark's own: a line's is the first, points' the second; a series
whose own colour an earlier one took gets the first colour still free). Hovering
over the plot shows a crosshair and the values at the nearest point of the
lines, as a ``<title>`` tooltip of the browser's own, so the chart needs no
script.
"""

from __future__ import annotations

import itertools
import math
from html import escape

from aquakin.core.charts.spec import ChartSpec, Series

__all__ = ["MAX_HOVER", "MAX_POINTS", "fmt", "to_svg"]

#: The most hover targets one chart carries; a longer series is sampled evenly.
MAX_HOVER = 240
#: The most points one series is drawn with: a longer line is thinned evenly, a
#: longer series of points to the lowest and highest of each run.
MAX_POINTS = 2000
#: What a missing value reads as in a tooltip: an en dash.
NO_VALUE = "\u2013"
#: The plot's margins, in pixels: room for the y ticks, the title and the x ticks.
LEFT, RIGHT, TOP, BOTTOM = 52, 12, 26, 22
#: A legend entry: the width of one character of its text, the gap between text
#: and marker, the marker's width and the gap to the next entry, in pixels.
CHAR_W, TEXT_GAP, MARKER_W, ENTRY_GAP = 4, 10, 16, 8
#: The mark each colour of the palette is drawn in without a ``-c<i>`` class.
_OWN_COLOUR = {"line": 0, "points": 1}
_MARK_CLASS = {"line": "ak-chart-line", "points": "ak-chart-dot"}


def fmt(value) -> str:
    """A value as a tooltip shows it: four significant figures, thousands
    grouped, never an exponent between 0.001 and a billion."""
    if value is None:
        return NO_VALUE
    value = float(value)
    if value == 0:
        return "0"
    size = abs(value)
    if size >= 1e9 or size < 1e-3:
        return f"{value:.3e}"
    if size >= 1000:
        return f"{value:,.0f}"
    decimals = max(0, 3 - math.floor(math.log10(size)))
    return f"{value:.{decimals}f}"


def _ticks(low: float, high: float, count: int = 4) -> list[float]:
    """Round tick values covering ``[low, high]``."""
    if not high - low > 1e-9 * max(abs(low), abs(high)):  # flat: centre it
        pad = 0.05 * abs(low) or 1.0
        low, high = low - pad, high + pad
    raw = (high - low) / count
    step = 10 ** math.floor(math.log10(raw))  # so step <= raw < 10 step
    step *= next(f for f in (1, 2, 5, 10) if raw <= f * step)
    start = math.floor(low / step) * step
    ticks = []
    value = start
    while value < high + step * 0.999:
        ticks.append(round(value, 12))
        value += step
    return ticks


def _tick_text(value: float, step: float) -> str:
    if abs(value) >= 10_000:
        return f"{value / 1000:,.0f}K" if step >= 1000 else f"{value:,.0f}"
    decimals = max(0, -math.floor(math.log10(step))) if step < 1 else 0
    return f"{value:,.{decimals}f}"


def _colours(series) -> list[int]:
    """Each series' colour: its mark's own, unless an earlier series took it."""
    taken: list[int] = []
    for s in series:
        own = _OWN_COLOUR[s.mark]
        taken.append(
            own if own not in taken else next(c for c in range(len(series) + 2) if c not in taken)
        )
    return taken


def _class(series: Series, colour: int) -> str:
    """A series' class: its mark's, and its colour's when not the mark's own."""
    own = _MARK_CLASS[series.mark]
    return own if colour == _OWN_COLOUR[series.mark] else f"{own} ak-chart-c{colour}"


def _axis_title(axis) -> str:
    """``label (unit)``, or either alone."""
    return f"{axis.label} ({axis.unit})".strip() if axis.unit else axis.label


class _Frame:
    """The plot's scales: data to pixels."""

    def __init__(self, spec: ChartSpec, points: list, width: int, height: int):
        self.plot_w, self.plot_h = width - LEFT - RIGHT, height - TOP - BOTTOM
        xs = [p[0] for p in points]
        ys = [p[1] for p in points] + [r.value for r in spec.references]
        t0, t1 = min(xs), max(xs)
        self.y_ticks = _ticks(min(ys), max(ys))
        self.x_ticks = _ticks(t0, t1, 5) if t1 > t0 else [t0]
        self.y0, self.y1 = self.y_ticks[0], self.y_ticks[-1]
        self.x_lo, self.x_hi = (t0, t1) if t1 > t0 else (t0 - 0.5, t0 + 0.5)

    def sx(self, v: float) -> float:
        return LEFT + (v - self.x_lo) / (self.x_hi - self.x_lo) * self.plot_w

    def sy(self, v: float) -> float:
        return TOP + self.plot_h - (v - self.y0) / ((self.y1 - self.y0) or 1.0) * self.plot_h


def _grid(f: _Frame) -> list[str]:
    """The y grid with its tick labels, and the x tick labels."""
    parts = []
    y_step = f.y_ticks[1] - f.y_ticks[0] if len(f.y_ticks) > 1 else 1.0
    for v in f.y_ticks:
        parts.append(
            f'<line class="ak-chart-grid" x1="{LEFT}" x2="{LEFT + f.plot_w}" '
            f'y1="{f.sy(v):.1f}" y2="{f.sy(v):.1f}"/>'
            f'<text class="ak-chart-axis" x="{LEFT - 6}" y="{f.sy(v) + 4:.1f}" '
            f'text-anchor="end">{_tick_text(v, y_step)}</text>'
        )
    x_step = f.x_ticks[1] - f.x_ticks[0] if len(f.x_ticks) > 1 else 1.0
    for v in f.x_ticks:
        if f.x_lo - 1e-12 <= v <= f.x_hi + 1e-12:
            parts.append(
                f'<text class="ak-chart-axis" x="{f.sx(v):.1f}" y="{TOP + f.plot_h + 16}" '
                f'text-anchor="middle">{_tick_text(v, x_step)}</text>'
            )
    return parts


def _legend(series: list, right: int) -> list[str]:
    """One entry per ``(colour, series)``, from the right edge leftwards: its
    text, then its marker to the left of it."""
    parts = []
    x = right
    for i, s in series:
        text_w = CHAR_W * len(s.label)
        parts.append(
            f'<text class="ak-chart-axis" x="{x}" y="16" text-anchor="end">{escape(s.label)}</text>'
        )
        marker_right = x - text_w - TEXT_GAP
        if s.mark == "line":
            parts.append(
                f'<line class="{_class(s, i)}" x1="{marker_right - MARKER_W}" '
                f'x2="{marker_right}" y1="12" y2="12"/>'
            )
        else:
            parts.append(
                f'<circle class="{_class(s, i)}" cx="{marker_right - MARKER_W // 2}" '
                f'cy="12" r="4"/>'
            )
        x = marker_right - MARKER_W - ENTRY_GAP
    return parts


def _spans(spec: ChartSpec, f: _Frame) -> list[str]:
    parts = []
    for span in spec.spans:
        a = f.sx(max(min(span.start, span.end), f.x_lo))
        b = f.sx(min(max(span.start, span.end), f.x_hi))
        if b <= a:
            continue  # outside the data's range
        parts.append(
            f'<rect class="ak-chart-span" x="{a:.1f}" y="{TOP}" width="{b - a:.1f}" '
            f'height="{f.plot_h}"/>'
        )
        if span.label:
            parts.append(
                f'<text class="ak-chart-axis" x="{a + 4:.1f}" y="{TOP + 12}">'
                f"{escape(span.label)}</text>"
            )
    return parts


def _references(spec: ChartSpec, f: _Frame) -> list[str]:
    return [
        f'<line class="ak-chart-ref" x1="{LEFT}" x2="{LEFT + f.plot_w}" '
        f'y1="{f.sy(r.value):.1f}" y2="{f.sy(r.value):.1f}"/>'
        f'<text class="ak-chart-axis" x="{LEFT + 4}" y="{f.sy(r.value) - 4:.1f}">'
        f"{escape(r.label)}</text>"
        for r in spec.references
    ]


def _extremes(points: list, limit: int) -> list:
    """``points`` thinned to at most ``limit``, over their whole span: split in
    order into ``limit // 2`` even runs, each keeps its lowest and its highest
    value (in their order), so an excursion is still drawn.

    Examples
    --------
    >>> _extremes([(0, 1.0), (1, 9.0), (2, 2.0), (3, 3.0), (4, 0.0), (5, 4.0)], 4)
    [(0, 1.0), (1, 9.0), (4, 0.0), (5, 4.0)]
    """
    if len(points) <= limit:
        return points
    runs = limit // 2
    kept = []
    for r in range(runs):
        run = points[r * len(points) // runs : (r + 1) * len(points) // runs]
        low = min(range(len(run)), key=lambda k: run[k][1])
        high = max(range(len(run)), key=lambda k: run[k][1])
        kept += [run[k] for k in sorted({low, high})]
    return kept


def _marks(spec: ChartSpec, f: _Frame) -> list[str]:
    """Each line as a polyline thinned to about :data:`MAX_POINTS` (its last,
    lowest and highest points kept, so a stated maximum is on the line), then each series of points, thinned to as many by :func:`_extremes`,
    with its tooltip."""
    parts = []
    unit_x = f" {spec.x.unit}" if spec.x.unit else ""
    colours = _colours(spec.series)
    for i, s in enumerate(spec.series):
        line = s.points
        if s.mark != "line" or not line:
            continue
        stride = max(1, math.ceil(len(line) / MAX_POINTS))
        ends = {
            len(line) - 1,
            *(pick(range(len(line)), key=lambda k: line[k][1]) for pick in (min, max)),
        }
        drawn = [line[k] for k in sorted({*range(0, len(line), stride), *ends})]
        path = " ".join(f"{f.sx(a):.1f},{f.sy(b):.1f}" for a, b in drawn)
        parts.append(f'<polyline class="{_class(s, colours[i])}" points="{path}"/>')
    at = f"{spec.x.name} = " if spec.x.name else ""
    for i, s in enumerate(spec.series):
        if s.mark != "points":
            continue
        who = f"{s.label} " if s.label else ""
        for a, b in _extremes(s.points, MAX_POINTS):
            tip = escape(f"{who}{at}{fmt(a)}{unit_x}: {fmt(b)} {s.unit}".rstrip())
            parts.append(
                f'<circle class="{_class(s, colours[i])}" cx="{f.sx(a):.1f}" cy="{f.sy(b):.1f}" r="4">'
                f"<title>{tip}</title></circle>"
            )
    return parts


def _hover(spec: ChartSpec, f: _Frame) -> list[str]:
    """A band per sampled point of the first line, with its crosshair, a dot
    on each line sharing its x values, and a tooltip of their values."""
    colours = _colours(spec.series)
    lines = [(colours[i], s) for i, s in enumerate(spec.series) if s.mark == "line" and s.points]
    if not lines:
        return []
    first = lines[0][1]
    shared = [(i, s) for i, s in lines if s.x == first.x]
    rows = [
        (x, [(i, s, s.y[k]) for i, s in shared])
        for k, x in enumerate(first.x)
        if x is not None and first.y[k] is not None
    ]
    rows = rows[:: max(1, math.ceil(len(rows) / MAX_HOVER))]
    unit_x = f" {spec.x.unit}" if spec.x.unit else ""
    at = f"{spec.x.name} = " if spec.x.name else ""
    edges = [LEFT] + [(f.sx(a[0]) + f.sx(b[0])) / 2 for a, b in itertools.pairwise(rows)]
    edges.append(LEFT + f.plot_w)
    parts = []
    for (x, values), (x_from, x_to) in zip(rows, itertools.pairwise(edges), strict=True):
        if len(values) == 1:
            said = f"{fmt(values[0][2])} {values[0][1].unit}".rstrip()
        else:
            said = "; ".join(f"{s.label} {fmt(y)} {s.unit}".rstrip() for _, s, y in values)
        tip = escape(f"{at}{fmt(x)}{unit_x}: {said}".rstrip())
        dots = "".join(
            f'<circle cx="{f.sx(x):.1f}" cy="{f.sy(y):.1f}" r="4"'
            + ("" if i == 0 else f' class="ak-chart-c{i}"')
            + "/>"
            for i, _, y in values
            if y is not None
        )
        parts.append(
            f'<g class="ak-chart-hit"><title>{tip}</title>'
            f'<rect x="{x_from:.1f}" y="{TOP}" width="{max(x_to - x_from, 0.5):.1f}" '
            f'height="{f.plot_h}"/>'
            f'<line x1="{f.sx(x):.1f}" x2="{f.sx(x):.1f}" y1="{TOP}" y2="{TOP + f.plot_h}"/>'
            f"{dots}</g>"
        )
    return parts


def to_svg(spec: ChartSpec, *, width: int = 420, height: int = 200) -> str:
    """Draw a chart as an SVG element.

    The title above the plot, the y grid with its ticks, the x ticks, the
    x-axis title (or, with more than one series to draw, a legend) at the top right,
    the spans, the reference lines, each line (2px) and each series of points,
    and the hover targets. A chart with no finite point says so.

    Parameters
    ----------
    spec : ChartSpec
        What to draw.
    width, height : int, optional
        The chart's size in pixels (it scales to its container).

    Returns
    -------
    str
        The ``<svg>`` element.

    Examples
    --------
    >>> from aquakin.core.charts import Axis, ChartSpec, Series
    >>> svg = to_svg(ChartSpec([Series("SNH", [0, 1], [3.0, 2.5])], x=Axis("time", "d")))
    >>> svg.startswith('<svg class="ak-chart"')
    True
    """
    parts = [
        f'<svg class="ak-chart" viewBox="0 0 {width} {height}" width="100%" '
        f'role="img" aria-label="{escape(spec.description)}">',
        f'<text class="ak-chart-title" x="{LEFT}" y="16">{escape(spec.title)}</text>',
    ]
    points = [p for s in spec.series for p in s.points]
    if not points:
        plot_h = height - TOP - BOTTOM
        parts.append(
            f'<text class="ak-chart-axis" x="{LEFT}" y="{TOP + plot_h / 2}">no finite values</text>'
        )
        return "".join(parts) + "</svg>"
    f = _Frame(spec, points, width, height)
    parts += _grid(f)
    right = LEFT + f.plot_w
    axis = _axis_title(spec.x)
    colours = _colours(spec.series)
    drawn = [(colours[i], s) for i, s in enumerate(spec.series) if s.points]
    if len(drawn) > 1:
        parts += _legend(drawn, right)
    elif axis:
        parts.append(
            f'<text class="ak-chart-axis" x="{right}" y="16" text-anchor="end">'
            f"{escape(axis)}</text>"
        )
    parts += _spans(spec, f) + _references(spec, f) + _marks(spec, f) + _hover(spec, f)
    return "".join(parts) + "</svg>"
