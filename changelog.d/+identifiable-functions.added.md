`aquakin.core.identifiable_functions` says what a batch experiment determines
when some parameters are not identifiable. `identifiable_functions` finds the
combinations every proved output symmetry leaves unchanged, such as
`(1 - fSI)*KX` and `KALK/x0[SALK]` for ASM3 with its online probes, proves each
one exactly, and shows the set complete when their gradients reach the rank
test's rank. `reparameterize` fixes one coordinate per symmetry (a parameter at
a chosen value, or an initial state taken as known) and certifies that
everything left is identifiable. `fix_parameters` (in `aquakin.core.rational`)
holds parameters of an exported system at known values.
