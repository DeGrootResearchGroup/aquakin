An influent that declares a unit for its time (`t`) or flow (`Q`) on a model
whose rate constants fix no time unit now raises `ValueError`, for both
`InfluentSeries` and `InfluentExpression`. There is nothing to convert such a
unit to, and it used to be silently left unconverted, so the feed ran on the
wrong clock. Give the values in the model's own time unit, or, for an
`InfluentExpression`, give its clock with `time_unit=`.
