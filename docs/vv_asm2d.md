# asm2d

**Verified** rate by rate against ASM2d's published equations; against the
BSM1-P benchmark, the effluent solids match and the ammonium and phosphate
differ by up to 13 %. **No comparison with measurements here.**

IWA Activated Sludge Model No. 2d (Henze et al. 1999, in the form of Henze et
al. 2000). Part of [Verification and validation](model_validation.md).

## What it is for

Nitrogen and biological phosphorus removal with chemical precipitation in
activated sludge plants. For a metabolic description of the
phosphorus-accumulating organisms (PHA, glycogen), see
[`asm2d_tud`](vv_asm2d_tud.md). Metal dosing here is a lumped precipitation
rate (`kPRE`, `kRED`) to calibrate to the plant;
[`asm2d_chemp`](vv_asm2d_chemp.md) computes the iron minerals from their
solubility, but leaves too much phosphate at neutral pH (see its limits).

## Verification

Every process rate, stoichiometric coefficient and species' dC/dt agrees to
round-off with an independent transcription of Henze et al. (2000)'s tables,
with the corrections of Hauduc et al. (2010), written before the model file was
read. Deliberate differences, each named in the test:

- the alkalinity in kmol/m³ (the report's mol/m³), and the temperature
  factors written to five or six decimals;
- one inert fraction for the three biomasses, where the report lists it per
  group with one value;
- the ferric hydroxide and phosphate per g P are 106.8/31 and 150.8/31, where
  the report prints 3.45 and 4.87 (0.15 % apart);
- below 1 mol/m³ of alkalinity the positivity limiter slows the processes
  that consume it, so dC/dt is the published one only above that; the rates
  themselves are the published ones at any alkalinity.

Against Gernaey & Jørgensen's (2004) simulation of the BSM1-P plant, the
effluent suspended solids agree within 0.1 g/m³ across the waste sludge
flows, but the effluent ammonium is 11–13 % higher and the phosphate 2–8 %
lower than the paper's simulation. The ammonium sits near the nitrifiers'
washout, where a 3 % change in their growth rate moves it by 9 %, so a small
difference between the two implementations is amplified there.

### Against another simulator

QSDsan (Li et al. 2022) is an independent open-source simulator that also
implements this model. With the same constants and states, all 21 process rates
agree to round-off. The coefficients differ by less than 0.4 %, by conventions:
QSDsan uses exact atomic weights and the printed 3.45 and 4.87 for the metal
salts, where aquakin has the published 12, 14, 31 and 64 and the ratios of the
molar masses. With those made equal, the coefficients and an aerated tank's
steady state agree to round-off. This compares two implementations, so it is
verification, not validation. The comparison is not repeated in the tests,
which already hold the model to the published tables.

```{figure} images/validation/asm2d_bsm1p.png
:alt: effluent suspended solids, ammonium and phosphate against waste sludge flow, model against the paper's simulation
:width: 100%
```

## Validation

### In the literature

We have found no study of ASM2d itself, with its published structure, against
plant measurements. Gernaey et al. (2004, Table 3) list a full-scale
calibration of ASM2 (Çinar et al. 1998), the model without denitrifying
phosphorus uptake, which is not ASM2d. Brun et al. (2002) calibrated a modified
ASM2d to a plant with a reconstructed influent, so it is not a comparison of
this model. Wang et al. (2025) calibrated and validated ASM2d with
nitrification split into two steps at a full-scale combined-sewage plant, in
dry and wet seasons; that too is a modified structure.

### In aquakin

No comparison with measurements here.

## Calibration checks

None.

## Limits

- The benchmark comparison differs in effluent ammonium by up to 13 %, near
  the nitrifiers' washout.

## Sources

- Gernaey, K.V. & Jørgensen, S.B. (2004). Benchmarking combined biological
  phosphorus and nitrogen removal wastewater treatment processes. *Control Eng.
  Pract.* 12(3), 357–373.
- Gernaey, K.V., van Loosdrecht, M.C.M., Henze, M., Lind, M. & Jørgensen, S.B.
  (2004). Activated sludge wastewater treatment plant modelling and simulation:
  state of the art. *Environ. Model. Softw.* 19(9), 763–783.
- Henze, M., Gujer, W., Mino, T. & van Loosdrecht, M. (2000). *Activated Sludge
  Models ASM1, ASM2, ASM2d and ASM3.* IWA Scientific and Technical Report No.
  9.
- Hauduc, H. et al. (2010). *Water Sci. Technol.* 61(4), 825–839.
- Li, Y., Zhang, X., Morgan, V.L., Lohman, H.A.C., Rowles, L.S., Mittal, S.,
  Kogler, A., Cusick, R.D., Tarpeh, W.A. & Guest, J.S. (2022). QSDsan: an
  integrated platform for quantitative sustainable design of sanitation and
  resource recovery systems. *Environ. Sci.: Water Res. Technol.* 8,
  2289–2303. Compared: QSDsan 1.5.5.
- Brun, R., Kühni, M., Siegrist, H., Gujer, W. & Reichert, P. (2002). Practical
  identifiability of ASM2d parameters – systematic selection and tuning of
  parameter subsets. *Water Res.* 36(16), 4113–4127.
- Wang, S., Mei, P., Liang, H., Shang, P., Vanrolleghem, P.A. & Li, Y. (2025).
  Assessment of the ASM2d two-step nitrification model across different
  seasons: Parameter calibration, microbial analysis, and model validation. *J.
  Environ. Chem. Eng.* 13, 117521.
