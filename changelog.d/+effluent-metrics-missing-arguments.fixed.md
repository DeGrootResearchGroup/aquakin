`effluent_averages` and `effluent_quality_index` given a time vector without
`Q_traj` or `model` raise a `TypeError` naming the missing arguments, instead of
Python's `'NoneType' object is not subscriptable` from inside the integral.
