"""Drawing a :class:`~aquakin.core.charts.ChartSpec` with matplotlib.

matplotlib is optional (the ``plot`` extra) and imported only when a chart is
drawn. The colours are matplotlib's own cycle, so a chart drawn here looks like
any other figure in the notebook it is drawn in.
"""

from __future__ import annotations

import numpy as np

from aquakin.core.charts.spec import Axis, ChartSpec

__all__ = ["axis_text", "draw", "require_matplotlib"]


def require_matplotlib():
    """Import and return ``matplotlib.pyplot``, with a helpful message if missing.

    matplotlib is an optional dependency, used only to draw charts (the
    ``plot()`` result helpers and :func:`draw`).

    Raises
    ------
    ImportError
        If matplotlib is not installed.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover - exercised only without mpl
        raise ImportError(
            "plot() requires matplotlib, an optional dependency. Install it with "
            "`pip install matplotlib` or `pip install aquakin[plot]`."
        ) from e
    return plt


def axis_text(axis: Axis) -> str:
    """An axis title as matplotlib draws it: ``label [unit]``, or either alone."""
    return f"{axis.label} [{axis.unit}]".strip() if axis.unit else axis.label


def _array(values) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def draw(spec: ChartSpec, ax=None, **kwargs):
    """Draw a chart on matplotlib axes.

    Each series is a line (or, for points, markers alone) labelled with its
    name; the axes are titled ``label [unit]``; with more than one series there
    is a legend. Reference lines are horizontal hairlines with their text, and
    spans shaded bands. A value that is ``None`` leaves a gap.

    Parameters
    ----------
    spec : ChartSpec
        What to draw.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. If ``None``, a new figure and axes are created.
    **kwargs
        Forwarded to ``ax.plot`` for every series (e.g. ``lw``, ``ls``, ``color``).

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Raises
    ------
    ImportError
        If matplotlib is not installed.

    Examples
    --------
    >>> from aquakin.core.charts import Axis, ChartSpec, Series, draw
    >>> spec = ChartSpec([Series("SNH", [0, 1], [3.0, 2.5])], x=Axis("time", "d"))
    >>> draw(spec).get_xlabel()  # doctest: +SKIP
    'time [d]'
    """
    plt = require_matplotlib()
    if ax is None:
        _, ax = plt.subplots()
    for s in spec.series:
        style = {"linestyle": "none", "marker": "o"} if s.mark == "points" else {}
        ax.plot(_array(s.x), _array(s.y), label=s.label, **{**style, **kwargs})
    for span in spec.spans:
        ax.axvspan(span.start, span.end, color="0.5", alpha=0.15, lw=0)
        if span.label:
            ax.annotate(
                span.label,
                (span.start, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(3, -12),
                textcoords="offset points",
                fontsize="small",
            )
    for ref in spec.references:
        ax.axhline(ref.value, color="0.45", lw=1)
        if ref.label:
            ax.annotate(
                ref.label,
                (0.0, ref.value),
                xycoords=("axes fraction", "data"),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize="small",
            )
    if spec.title:
        ax.set_title(spec.title)
    ax.set_xlabel(axis_text(spec.x))
    ax.set_ylabel(axis_text(spec.y))
    if len(spec.series) > 1:
        ax.legend()
    return ax
