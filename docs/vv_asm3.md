# asm3

**Verified** rate by rate against ASM3's published equations. **Validated** in
the literature at pilot and full scale (Koch et al. 2000), and here on the
batch tests Koch's constants came from.

ASM3 (Gujer et al. 1999, in the corrected form of Henze et al. 2000). Part of
[Verification and validation](model_validation.md).

## What it is for

COD removal through storage, nitrification and denitrification in activated
sludge. No phosphorus: see [`asm3_biop`](vv_asm3_biop.md).

## Verification

Every process rate, stoichiometric coefficient and species' dC/dt agrees to
round-off with an independent transcription of ASM3 (Gujer et al. 1999, as
corrected in Henze et al. 2000), written from the papers before the model
file was read: at 10, 15 and 20 °C, at states where every switching function
is away from 0 and 1, and with every constant scaled by its own factor. Six
planted errors that conserve COD and nitrogen each fail the comparison. Two
differences from the paper are deliberate: the alkalinity is in kmol/m³ (the
paper's mol/m³), and each Arrhenius factor is written to six decimals, so the
10 °C constants are the paper's to a few parts in a million.

## Validation

### In the literature

Koch et al. (2000) proposed a parameter set for ASM3 from batch tests on
Swiss municipal wastewater and compared the model with diurnal ammonium and
nitrate in the compartments of one pilot and three full-scale plants
(Tüffenwies, Neugut–Dübendorf, Zürich–Werdhölzli and Zürich–Glatt; their
Figs 7, 10, 12 and 14), refitting the nitrifiers' maximum growth rate for each
plant (0.9–2.0 d⁻¹, their Table 2). Gernaey et al. (2004, Table 3) list this
study among the full-scale calibrations judged sufficiently accurate for
their purpose.

### In aquakin

On **own source** data, Koch's batch tests (their Figs 4 and 5, part of the
set their constants were fitted on), with Koch's constants: within the scatter
of the points about the authors' own curve (0.7–1.2 times it). The default
constants of Gujer et al. miss by 2.8–4.2 times, with more biomass than the
sludge could hold.

```{figure} images/validation/asm3_koch_batch.png
:alt: oxygen uptake and denitrification rates of three batch tests, Koch's Table 3 and the shipped defaults against measured
:width: 100%

The biomass and slowly degradable COD of each mixture (and the dose of Fig. 5)
are not published, so they are fitted to each test, as the authors did.
```

## Calibration checks

```{figure} images/validation/asm3_koch_calibration.png
:alt: oxygen uptake of three acetate and fermentation-product tests, fitted kinetics against measured
:width: 100%

Koch's set misses their Figs 2 and 3. Fitting qSTO, µH and KS within the
published range reaches Fig. 2: qSTO alone on the left (3.0 /d at 15 °C), all
three on the right (qSTO 3.5 /d), though the two imply different temperature
coefficients. Fig. 3 is reached only with µH on its lower bound, so that miss
is not one of constants.
```

## Limits

- The storage plateau on fermentation products (Koch's Fig. 3) is reached
  only with a growth rate on its bound.
- The default constants describe Koch's sludge poorly; use Koch's set or
  calibrate.

## Sources

- Gernaey, K.V. et al. (2004). Activated sludge wastewater treatment plant
  modelling and simulation: state of the art. *Environ. Model. Softw.* 19(9),
  763–783.
- Gujer, W., Henze, M., Mino, T. & van Loosdrecht, M. (1999). Activated Sludge
  Model No. 3. *Water Sci. Technol.* 39(1), 183–193.
- Henze, M., Gujer, W., Mino, T. & van Loosdrecht, M. (2000). *Activated Sludge
  Models ASM1, ASM2, ASM2d and ASM3.* IWA Scientific and Technical Report No.
  9.
- Koch, G., Kühni, M., Gujer, W. & Siegrist, H. (2000). Calibration and
  validation of activated sludge model no. 3 for Swiss municipal wastewater.
  *Water Res.* 34(14), 3580–3590.
