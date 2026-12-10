The structural identifiability tools accept measured quantities that are not a
single species, so a soluble COD or a TKN can be a sensor.
`aquakin.plant.composition_expression(model, "TKN")` writes a composition
channel (COD, TKN, NOx, TN, TP; `phase="soluble"` for a filtered sample) as an
exact expression of the species and the composition parameters, from the
model's declared composition and with the species the channel measures;
`rational_system(..., observables={"TKN": ...})` takes it, and
`local_identifiability`, `find_symmetries`, `certify`, `sensor_lattice` and the
StructuralIdentifiability.jl writer take an observable's name wherever they take
a species.
