More unit settings are plant parameters, named `"<unit>.<setting>"`, so
sensitivities, identifiability checks and calibration can include them: the
Takács settler's settling parameters `v0`, `vmax`, `rh`, `rp` and `fns`; an
aerated tank's `alpha`, `beta` and `do_sat`, under DO control too; an SBR's
`do_sat` and each aerated phase's kLa (`"<sbr>.<phase>.kla"`, so aerated
phases must have distinct names); the primary clarifier's `f_corr` and `f_X`;
and each port's fraction of a `RatioSplitter` but the last, which takes what
the others leave so the fractions keep their sum. Each starts at the value the
unit was built with, and a plant gives the same results as before. A plant's
parameter vector grows by these entries, so a full-length vector saved from an
earlier version raises a `ValueError` naming the expected length; index plant
parameters by name with `plant.parameter_index`.
