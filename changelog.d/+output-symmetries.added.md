`aquakin.core.symmetries` proves the structural identifiability verdicts of a
batch experiment. `find_symmetries` finds the affine transformations of states
and parameters that leave the measured species unchanged (translations of
states no rate reads, joint scalings, shifts between composition factors) and
proves each one exactly; `certify` combines them with `local_identifiability`
into a certificate: when they span the rank test's deficiency, the rank is
exact and every parameter and initial state is proved identifiable or not, with
the symmetry that moves each non-identifiable one. Every case of ASM1, ASM3, the
two-step nitrification ASM3 and both N2O models is proved this way.
