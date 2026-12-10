`aquakin.core.parametric_symmetries` finds output symmetries whose
coefficients are polynomials in the parameters, which an affine search
misses: for example, with TKN measured, the field that trades one inert
fraction for another at a rate set by their nitrogen contents.
`prove_identifiability` runs both searches and certifies the rank test's
verdicts. `verify_symmetry` and `certify` accept the new `PolynomialSymmetry`,
and `certify_sensor_sets` uses `prove_identifiability`, so the sensor sets
that include TKN are now proved for ASM3.
