`aic`, `aicc`, `bic` and `compare_models` given a `CalibrationResult` that
carries a log-likelihood but not how many quantities it estimated from how many
observations raise a `ValueError` saying so, instead of a `TypeError` from
inside the arithmetic. A result returned by `calibrate` or `Plant.calibrate`
records both, as before.
