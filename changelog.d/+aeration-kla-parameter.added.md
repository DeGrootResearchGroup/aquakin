An open-loop tank's aeration `kla` is a plant parameter, named `"<tank>.kla"`
(`"tank3.kla"` in BSM1 and BSM2), so steady-state and dynamic sensitivities,
calibration and design can include aeration alongside the kinetic parameters
and pump flows. The value given to `Aeration(kla=...)` is its default, and the
aeration energy reports the kLa in the parameter vector. Because a plant's
parameter vector now has one more entry per open-loop aerated tank, a full-length
vector saved from an earlier version raises a `ValueError` naming the expected
length; a kinetic-only vector, such as `bsm2_parameters()` returns, still works
unchanged. Index plant parameters by name with `plant.parameter_index`, not by
position.
