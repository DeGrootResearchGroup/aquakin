"""Charts: a plain description (:class:`ChartSpec`) and the renderers that draw it.

Builders that know what the numbers mean make a spec (a reactor's species,
a plant's streams); the renderers here know nothing of them: :func:`to_svg`
draws SVG in pure Python (the editor, the documentation) and :func:`draw`
draws on matplotlib axes (notebooks, PNG and PDF; the optional ``plot`` extra).
"""

from aquakin.core.charts.mpl import draw
from aquakin.core.charts.spec import KINDS, MARKS, Axis, ChartSpec, Reference, Series, Span
from aquakin.core.charts.svg import to_svg

__all__ = [
    "KINDS",
    "MARKS",
    "Axis",
    "ChartSpec",
    "Reference",
    "Series",
    "Span",
    "draw",
    "to_svg",
]
