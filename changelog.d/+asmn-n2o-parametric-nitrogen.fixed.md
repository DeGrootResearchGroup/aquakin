`asmn_n2o` now declares the nitrogen contents of its biomass (`XB_H`, `XB_AOB`,
`XB_NOB`) and debris (`XP`) as the parameters `i_XB` and `i_XD` rather than
fixed numbers. The TKN and TN measurement channels, `check_conservation` and the
identifiability analysis now follow those parameters when they change, so a
calibration that fits `i_XB` sees total nitrogen move with it. Results at the
default parameters are unchanged.
