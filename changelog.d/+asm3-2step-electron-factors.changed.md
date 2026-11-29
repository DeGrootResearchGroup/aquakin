The `asm3_2step` models (and the anammox, comammox and N₂O variants) no longer
declare the electron-equivalent factors `iCOD_NO3NO2`, `iCOD_NO2N2`, `iNO3_N2`,
`iO2_AOB` and `iO2_NOB` as parameters. Electron counts fix them (8/7, 12/7,
40/14, 48/14 and 16/14 g per g N), and calibrating any one of them broke the
model's COD balance. They are now written into the stoichiometry as those
fractions. Simulation results are unchanged; a calibration that named one of
them must drop it, and these models' parameter vectors are five entries shorter.
