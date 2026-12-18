The ASM1 ↔ ADM1 interfaces read the nitrogen contents they carry across from the
connected models' parameters in the run: `N_aa`, `N_xc`, `N_bac` and `N_I` of
ADM1, and `i_XB` and `i_XP` of ASM1. A calibration or a sensitivity of one of
them now moves the interface with the model, so nitrogen stays conserved; before,
the interfaces kept the BSM2 values and a moved protein content, for one, made
nitrogen at the digester. The ASM1 biomass fed to the digester carries ASM1's
`i_XB` rather than ADM1's `N_bac`. A translator of your own can read its models'
parameters through the new `ParameterizedTranslator` protocol.
