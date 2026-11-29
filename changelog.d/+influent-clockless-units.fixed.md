An `InfluentExpression` that declares a flow unit (`units={"Q": ...}`) on a
model whose rate constants fix no time unit, and is given no clock of its own,
now raises `ValueError`. The unit used to be silently ignored, so the feed's
flow was read unconverted. Give the expression its clock with `time_unit=` (or
`units["t"]`). `InfluentSeries` is unchanged: it keeps such units and converts
from them when it is put on a clock.
