"""Charts: a plain description (:class:`ChartSpec`) and the renderers that draw it.

Builders that know what the numbers mean make a spec (a reactor's species,
a plant's streams); the renderers here know nothing of them: :func:`to_svg`
draws SVG in pure Python (the editor, the documentation), :func:`draw` draws
on matplotlib axes (notebooks; the optional ``plot`` extra) and :func:`to_png`
draws a PNG with it; :func:`summarize` says in words what a chart shows.
"""

from aquakin.core.charts.mpl import draw, to_png
from aquakin.core.charts.spec import KINDS, MARKS, Axis, ChartSpec, Reference, Series, Span
from aquakin.core.charts.svg import to_svg
from aquakin.core.charts.text import summarize

__all__ = [
    "KINDS",
    "MARKS",
    "Axis",
    "ChartSpec",
    "Reference",
    "Series",
    "Span",
    "draw",
    "summarize",
    "to_png",
    "to_svg",
]
