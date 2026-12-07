"""A chart as plain data: what is drawn, never how.

A :class:`ChartSpec` is made by a builder that knows what the numbers mean (a
stream's channels, a fit against its data) and drawn by a renderer that does
not (:func:`~aquakin.core.charts.to_svg`, :func:`~aquakin.core.charts.draw`).
It holds only numbers and text, so :meth:`ChartSpec.to_dict` goes to JSON for
the editor's worker and the assistant's tools, and :meth:`ChartSpec.from_dict`
reads it back.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["KINDS", "MARKS", "Axis", "ChartSpec", "Reference", "Series", "Span"]

#: What a chart's x-axis is: the plant clock (``"time"``) or any quantity (``"xy"``).
KINDS = ("time", "xy")
#: How a series is drawn: a line through its points, or its points alone.
MARKS = ("line", "points")


def _values(values) -> tuple[float | None, ...]:
    """``values`` as a tuple of floats, a missing or non-finite value as ``None``
    (JSON holds no NaN, and a renderer skips a ``None``)."""
    out = []
    for v in values:
        v = None if v is None else float(v)
        out.append(v if v is not None and math.isfinite(v) else None)
    return tuple(out)


@dataclass(frozen=True)
class Axis:
    """An axis's title and unit.

    Parameters
    ----------
    label : str, optional
        The quantity (``"time"``, ``"SNH"``); an axis with neither label nor
        unit is drawn without a title.
    unit : str, optional
        Its unit (``"d"``, ``"g_N/m³"``); a renderer writes it after the label.
    symbol : str, optional
        A short name for the hover text (``"t = 0.5 d"``); the label when empty.
    """

    label: str = ""
    unit: str = ""
    symbol: str = ""

    @property
    def name(self) -> str:
        """What the hover text calls the axis: its symbol, else its label."""
        return self.symbol or self.label


@dataclass(frozen=True, init=False)
class Series:
    """One series of points.

    Parameters
    ----------
    label : str
        Its name in the legend (a chart of one series has no legend).
    x, y : sequence of float or None
        The points, equally long; a pair holding a ``None`` (or a value that is
        not finite) is not drawn.
    unit : str, optional
        The unit of ``y``, for the hover text.
    mark : {"line", "points"}, optional
        A line through the points (default), or the points alone (data).

    Raises
    ------
    ValueError
        If ``x`` and ``y`` differ in length or ``mark`` is not one of
        :data:`MARKS`.
    """

    label: str
    x: tuple[float | None, ...]
    y: tuple[float | None, ...]
    unit: str
    mark: str

    def __init__(
        self, label: str, x: Iterable = (), y: Iterable = (), unit: str = "", mark: str = "line"
    ):
        for name, value in (("label", label), ("x", _values(x)), ("y", _values(y))):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "unit", unit)
        object.__setattr__(self, "mark", mark)
        if len(self.x) != len(self.y):
            raise ValueError(
                f"series {self.label!r}: {len(self.x)} x values but {len(self.y)} y values"
            )
        if self.mark not in MARKS:
            raise ValueError(f"series {self.label!r}: mark {self.mark!r} is not one of {MARKS}")

    @property
    def points(self) -> list[tuple[float, float]]:
        """The ``(x, y)`` pairs that are drawn (both values finite)."""
        return [
            (a, b) for a, b in zip(self.x, self.y, strict=True) if a is not None and b is not None
        ]


@dataclass(frozen=True)
class Reference:
    """A horizontal line at a value of y (a permit limit, a threshold).

    Parameters
    ----------
    value : float
    label : str, optional
        Written beside the line.
    """

    value: float
    label: str = ""


@dataclass(frozen=True)
class Span:
    """A shaded band between two values of x (the worst period).

    Parameters
    ----------
    start, end : float
    label : str, optional
        Written in the band.
    """

    start: float
    end: float
    label: str = ""


@dataclass(frozen=True, init=False)
class ChartSpec:
    """A chart: its series on one pair of axes, with reference lines and spans.

    Every series shares the y-axis, so a builder puts on one chart only what
    has one unit.

    Parameters
    ----------
    series : sequence of Series
    x, y : Axis, optional
        The axes' titles and units.
    kind : {"time", "xy"}, optional
        Whether x is the clock of a run (default) or another quantity.
    title : str, optional
        Written above the plot.
    description : str, optional
        What the chart shows, in words (a screen reader's text).
    references : sequence of Reference, optional
    spans : sequence of Span, optional

    Raises
    ------
    ValueError
        If ``kind`` is not one of :data:`KINDS`.

    Examples
    --------
    >>> spec = ChartSpec(
    ...     [Series("SNH", x=[0.0, 1.0], y=[3.0, 2.5], unit="g_N/m³")],
    ...     x=Axis("time", "d", "t"),
    ...     y=Axis("SNH", "g_N/m³"),
    ... )
    >>> ChartSpec.from_dict(spec.to_dict()) == spec
    True
    """

    series: tuple[Series, ...]
    x: Axis
    y: Axis
    kind: str
    title: str
    description: str
    references: tuple[Reference, ...]
    spans: tuple[Span, ...]

    def __init__(
        self,
        series: Iterable[Series] = (),
        x: Axis | None = None,
        y: Axis | None = None,
        kind: str = "time",
        title: str = "",
        description: str = "",
        references: Iterable[Reference] = (),
        spans: Iterable[Span] = (),
    ):
        if kind not in KINDS:
            raise ValueError(f"chart kind {kind!r} is not one of {KINDS}")
        fields = {
            "series": tuple(series),
            "x": x if x is not None else Axis(),
            "y": y if y is not None else Axis(),
            "kind": kind,
            "title": title,
            "description": description,
            "references": tuple(references),
            "spans": tuple(spans),
        }
        for name, value in fields.items():
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict:
        """The chart as plain data (lists, strings, numbers and ``None``), for JSON."""
        return {
            "kind": self.kind,
            "title": self.title,
            "description": self.description,
            "x": vars(self.x).copy(),
            "y": vars(self.y).copy(),
            "series": [
                {"label": s.label, "x": list(s.x), "y": list(s.y), "unit": s.unit, "mark": s.mark}
                for s in self.series
            ],
            "references": [vars(r).copy() for r in self.references],
            "spans": [vars(s).copy() for s in self.spans],
        }

    @classmethod
    def from_dict(cls, data: dict) -> ChartSpec:
        """Read a chart written by :meth:`to_dict`.

        Raises
        ------
        TypeError
            If an entry holds a field these classes do not have.
        """
        return cls(
            series=[Series(**s) for s in data.get("series", [])],
            x=Axis(**data.get("x", {})),
            y=Axis(**data.get("y", {})),
            kind=data.get("kind", "time"),
            title=data.get("title", ""),
            description=data.get("description", ""),
            references=[Reference(**r) for r in data.get("references", [])],
            spans=[Span(**s) for s in data.get("spans", [])],
        )
