More operating settings are plant parameters, named `"<unit>.<setting>"`, so
steady-state and dynamic sensitivities, calibration and design can include them
alongside the kinetic parameters, pump flows and aeration kLa: an MBR's wasting
flow (its SRT), membrane rejection, membrane area and fouling rates; a PI
controller's setpoint, including the DO setpoint of `Aeration(do_setpoint=...)`
(`"<tank>_aeration.setpoint"`) and the setpoint of a feedback `DosingUnit`; a
fixed dose flow; the headspace digester's `kla` and `k_p`; a storage tank's
release flow or level-controller settings; an SBR's decant flow, and its fill
flow from a holding volume; UV intensity and chlorine dose; the thickener's
target and capture; the ideal clarifier's capture efficiency; and a hydraulic
delay's time constant. Each starts at the value the unit was built with. A
plant's parameter vector grows by one entry per such setting, so a full-length
vector saved from an earlier version raises a `ValueError` naming the expected
length; a kinetic-only vector still works. Index plant parameters by name with
`plant.parameter_index`, not by position.
