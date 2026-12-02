A membrane bioreactor's fouling coefficients are plant parameters, named
`"<unit>.fouling_rate"` and `"<unit>.fouling_relax"`, so sensitivities,
identifiability checks and calibration can include them. The values given to
`MBRUnit` are their defaults. A plant with an `MBRUnit` has two more entries in
its parameter vector, so a full-length vector saved from an earlier version
raises a `ValueError` naming the expected length; index plant parameters by
name with `plant.parameter_index`.
