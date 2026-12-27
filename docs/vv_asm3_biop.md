# asm3_biop

**Verified** rate by rate against the EAWAG Bio-P module's published
equations. **Validated in the literature** by its authors' pilot and
full-scale calibration; compared here, it matches only in part.

ASM3 with the EAWAG Bio-P module (Rieger et al. 2001). Part of
[Verification and validation](model_validation.md).

## What it is for

Biological phosphorus removal with ASM3, for diluted municipal wastewater like
the Swiss plants it was calibrated on. It has no glycogen: its authors found
glycogen unnecessary there (Rieger et al. 2001, p. 3888), so enrichments that
run on glycogen are outside its intended use.

## Verification

Every process rate, stoichiometric coefficient and species' dC/dt agrees to
round-off with an independent transcription of Rieger et al. (2001), with the
corrections of Hauduc et al. (2010), written from the paper before the model
file was read. Two differences are deliberate: bicarbonate in kmol/m³ (the
paper's mol/m³), and the temperature factors written to six decimals.

## Validation

### In the literature

Rieger et al. (2001) calibrated the module on measurements at the Neugut plant
(Dübendorf) and the Tüffenwies pilot plant (Zürich), on top of Koch et al.'s
ASM3 constants from the same two. Gernaey et al. (2004, Table 3) list it among
the full-scale calibrations judged sufficiently accurate for their purpose.

### In aquakin

Compared here, with partial agreement:

- **Rieger et al.'s own anaerobic batch** (**own source**): the phosphate
  release runs at 460 g P/m³/d at 20 °C against about 240 measured. See the
  calibration check below.
- **Smolders et al.'s acetate-fed enrichment** (data independent of the
  constants, outside the intended use): the anaerobic phosphate plateau at 5 d
  (8 % low), the poly-P after the anaerobic phase at 8 d (7 % high) and the
  aerobic PHA at 8 d (9 %) match. The rest misses: the phosphate released per
  acetate is the model's 0.35 g P/g COD against 0.45–0.52, so the anaerobic
  plateau is 22–30 % low at 8 and 20 d, and the PHA plateau 20–31 % low.
- **Haarlem return sludge** (Brdjanovic et al. 2000): the phosphate released
  per acetate, 0.29 ± 0.04 g P/g COD over five tests, puts the model's 0.35
  within two standard deviations.
- **Makinia et al.'s (2005) batch tests**: the specific nitrification rate
  rises with temperature from 10 to 20 °C as measured (slope 0.108–0.109 /K
  against 0.107 ± 0.015); its absolute value is undetermined, because the
  batch DO is not stated. Of two nitrate-uptake tests, one is within 20 % but
  cannot detect too fast a rate, and the other is undetermined.

```{figure} images/validation/asm3_biop_smolders.png
:alt: acetate, phosphate, PHA and poly-P over Smolders' cycles at three sludge ages, shipped defaults and a calibration check against measured
:width: 100%

Smolders' cycles, outside the model's intended use (the enrichment ran on
glycogen, which the model leaves out). The grey line ends the anaerobic phase.
The dotted calibration check fits YPO4 and qPHA beyond their published ranges.
```

```{figure} images/validation/asm3_biop_makinia.png
:alt: specific nitrification rate against temperature and nitrate over two anoxic tests, shipped defaults and Makinia's set against measured
:width: 100%

Left: the nitrification rate per MLSS against temperature; the shipped model
sits 9–27 % below the measured rate at DO 2 g O₂/m³ but rises with temperature
as it does. Middle and right: nitrate in the two anoxic tests, the bands
spanning the two wastewater doses and two VSS/COD conversions. Makinia's set
is the published set `makinia_2005`: their Table 4 values with the lower
temperature factor for PAO growth (1.04) that their text gives.
```

A whole-plant check (the Tüffenwies pilot, Rieger's Fig. 10) put 3 of 9 tank
means inside bands set beforehand; it is not used as evidence: only the
average influent is tabulated and the result flips with the wastage flow.

## Calibration checks

```{figure} images/validation/asm3_biop_anaerobic.png
:alt: phosphate and filtered COD in the anaerobic phase, shipped defaults and two fits against measured
:width: 100%

Rieger et al.'s anaerobic batch. Fitting qPHA alone (2.98 ± 0.13 /d, ASM2d's
value) reaches the filtered COD but leaves the phosphate 3.9 g P/m³ high at
0.25 d. Three constants together reach both only with KSS_PAO on its bound.
The levelling-off by 0.25 d points to a state the paper does not give, or a
process the model lacks. The batch temperature is not reported.
```

The ± is one standard deviation, widened by the misfit where the model misses by more
than the measurements scatter. One factor covers all quantities and cycles of a fit.

On Smolders' cycles, YPO4 and qPHA fitted to the anaerobic acetate and
phosphate go beyond their published ranges (0.443 ± 0.017 and 9.4 ± 0.6 /d,
against 0.35–0.40 and 3–6 /d), and 1.2–3.4 times the plateau scatter still
remains: constants within their ranges cannot reach those data.

## Limits

- The anaerobic phase misses its own source data, and calibration closes it
  only with a constant on its bound.
- No glycogen; not for enrichments or wastewaters where glycogen matters.
- The aerobic and anoxic uptake phases of Rieger's batch are not tested:
  across the unreported heterotroph biomass, slowly degradable COD and
  temperature, their misfit ranges from −7 to +25 g P/m³.

## Sources

- Brdjanovic, D., van Loosdrecht, M.C.M., Versteeg, P., Hooijmans, C.M.,
  Alaerts, G.J. & Heijnen, J.J. (2000). Modeling COD, N and P removal in a
  full-scale WWTP Haarlem Waarderpolder. *Water Res.* 34(3), 846–858.
- Gernaey, K.V. et al. (2004). *Environ. Model. Softw.* 19(9), 763–783.
- Hauduc, H. et al. (2010). A systematic approach for model verification:
  application on seven published activated sludge models. *Water Sci. Technol.*
  61(4), 825–839.
- Makinia, J., Rosenwinkel, K.-H. & Spering, V. (2005). Long-term simulation of
  the activated sludge process at the Hanover-Gümmerwald pilot WWTP. *Water
  Res.* 39(8), 1489–1502.
- Rieger, L., Koch, G., Kühni, M., Gujer, W. & Siegrist, H. (2001). The EAWAG
  Bio-P module for activated sludge model No. 3. *Water Res.* 35(16),
  3887–3903.
- Smolders, G.J.F., van der Meij, J., van Loosdrecht, M.C.M. & Heijnen, J.J.
  (1995). A structured metabolic model for anaerobic and aerobic stoichiometry
  and kinetics of the biological phosphorus removal process. *Biotechnol.
  Bioeng.* 47(3), 277–287.
