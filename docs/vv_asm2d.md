# asm2d

**Verified in part**, against the BSM1-P benchmark simulation (effluent solids
match; ammonium and phosphate differ by up to 13 %). **No comparison with
measurements here.**

IWA Activated Sludge Model No. 2d (Henze et al. 1999, in the form of Henze et
al. 2000). Part of [Verification and validation](model_validation.md).

## What it is for

Nitrogen and biological phosphorus removal with chemical precipitation in
activated sludge plants. For a metabolic description of the
phosphorus-accumulating organisms (PHA, glycogen), see
[`asm2d_tud`](vv_asm2d_tud.md); for iron dosing, see
[`asm2d_chemp`](vv_asm2d_chemp.md).

## Verification

Against Gernaey & Jørgensen's (2004) simulation of the BSM1-P plant: the
effluent suspended solids agree within 0.1 g/m³ across the waste sludge flows,
but the effluent ammonium is 11–13 % higher and the phosphate 2–8 % lower than
the paper's simulation. The ammonium sits near the nitrifiers' washout, where
a 3 % change in their growth rate moves it by 9 %.

```{figure} images/validation/asm2d_bsm1p.png
:alt: effluent suspended solids, ammonium and phosphate against waste sludge flow, model against the paper's simulation
:width: 100%
```

Beyond that, the nitrifier and PAO processes read their own constants, two of
the published constants match in value, and the decay and precipitation
processes have the published signs. No rate-by-rate check against Henze et
al.'s matrix yet.

## Validation

### In the literature

No study of ASM2d itself against plant measurements is held here.
Gernaey et al. (2004, Table 3) list a full-scale calibration of ASM2 (Çinar et
al. 1998), the model without denitrifying phosphorus uptake, which is not
ASM2d. Brun et al. (2002) calibrated a modified ASM2d to a plant with a
reconstructed influent, so it is not a comparison of this model.

### In aquakin

No comparison with measurements here.

## Calibration checks

None.

## Limits

- The benchmark comparison differs in effluent ammonium by up to 13 %, near
  the nitrifiers' washout.

## Sources

Gernaey, K.V. & Jørgensen, S.B. (2004). Benchmarking combined biological
phosphorus and nitrogen removal wastewater treatment processes. *Control Eng.
Pract.* 12(3), 357–373. Gernaey, K.V., van Loosdrecht, M.C.M., Henze, M.,
Lind, M. & Jørgensen, S.B. (2004). Activated sludge wastewater treatment plant
modelling and simulation: state of the art. *Environ. Model. Softw.* 19(9),
763–783. Henze, M., Gujer, W., Mino, T. & van Loosdrecht, M. (2000).
*Activated Sludge Models ASM1, ASM2, ASM2d and ASM3.* IWA Scientific and
Technical Report No. 9. Brun, R., Kühni, M., Siegrist, H., Gujer, W. &
Reichert, P. (2002). Practical identifiability of ASM2d parameters –
systematic selection and tuning of parameter subsets. *Water Res.* 36(16),
4113–4127.
