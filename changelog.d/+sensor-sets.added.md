`aquakin.core.sensor_sets` finds the minimal sets of measured species that make
chosen parameters and initial states structurally identifiable. `sensor_lattice`
screens every subset of the candidate sensors with the rank test, computing
each candidate's rows once; `certify_sensor_sets` proves the minimal sufficient
sets and the largest insufficient ones, which by monotonicity proves the verdict
for every subset of the candidates.
