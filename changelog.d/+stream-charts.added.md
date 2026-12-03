Charts of a plant's streams: `aquakin.plant.stream_chart` charts channels of one
or more streams (species, flow, temperature in °C, the measurements such as TN
and TSS, BOD, or a measure expression) over time, from a solution in memory or
from saved results alike, with each channel's unit. It gives a `ChartSpec`
(`aquakin.core.charts`), a plain description of the chart that goes to JSON;
`to_svg` draws it as SVG without any extra dependency, and `draw` draws it on
matplotlib axes (the `plot` extra). `sol.plot(...)` is now drawn the same way
and gives the same figure as before.
