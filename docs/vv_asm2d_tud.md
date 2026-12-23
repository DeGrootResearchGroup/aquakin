# asm2d_tud

**Verified** rate by rate against the TUD model's published equations.
**Validated in the literature** at full scale by its authors; here, on the
laboratory cycles its stoichiometry came from.

ASM2d with the Delft (TUD) metabolic model of the phosphorus-accumulating
organisms, as given in Meijer (2004). Part of
[Verification and validation](model_validation.md).

## What it is for

Biological phosphorus removal with the PAOs' internal storage (PHA, glycogen,
poly-P) described metabolically, alongside nitrogen and COD removal.

## Verification

Every process rate, stoichiometric coefficient and species' dC/dt agrees to
round-off with an independent transcription of Meijer (2004, Appendix III),
with the corrections of Hauduc et al. (2010), written from the thesis before
the model file was read. Deliberate differences, each named in the test:

- bicarbonate in kmol/m³ (the thesis's mol/m³), and temperature factors
  written to six decimals;
- the PAO yields and the maintenance coefficients (0.06, 0.09) are the
  thesis's printed values rather than their formulas, and the anaerobic
  phosphate yield is 0.35 with no pH dependence (the formula gives 0.348 at
  pH 7.0);
- the nitrate and N₂ coefficients use 40/14 and 64/14 where the thesis prints
  2.86 and 4.57;
- one acetate and one ammonium affinity shared by heterotrophs and PAO, and
  the heterotrophs' phosphate affinity for the autotrophs, where the thesis
  lists each twice with one value;
- the poly-P and glycogen formation divide by stores floored at
  0.001 X_PAO, a guard that is the identity at the compared states.

## Validation

### In the literature

The metabolic bio-P model was applied to three Dutch full-scale plants, each
calibrated and judged sufficiently accurate for its purpose (Gernaey et al.
2004, Table 3), but in different versions:

- Holten (van Veldhuizen et al. 1999) and Haarlem Waarderpolder (Brdjanovic
  et al. 2000): ASM2 combined with the Delft metabolic bio-P model, an earlier
  form than this one.
- Hardenberg (Meijer et al. 2001): the metabolic model integrated in ASM2d,
  the form this model follows. The authors report that it "can be applied for
  modelling full-scale wwtp's, without extensive parameter adjustments", after
  correcting the plant's operational data by mass balances and calibrating an
  oxygen half-saturation constant and the influent's slowly degradable
  fraction.

### In aquakin

On **own source** data: the stoichiometry was derived from Smolders' and
Kuba's laboratory SBR cycles; the default kinetic constants are Meijer's
full-scale set, not fitted to them. The anaerobic phase matches (plateaus
within 10 %); the aerobic and anoxic phases miss by 10–30 %, and calibration
closes every miss.

```{figure} images/validation/asm2d_tud_smolders.png
:alt: acetate, phosphate, PHB, glycogen and ammonium over Smolders' cycles at three sludge ages, three parameter sets against measured
:width: 100%
```

```{figure} images/validation/asm2d_tud_kuba.png
:alt: acetate, phosphate, PHB, glycogen and nitrate over Kuba's cycles at two sludge ages, three parameter sets against measured
:width: 100%

Kuba's temperature is known only within 20–25 °C, so the model runs at both,
shaded between. The curves start after the 10 min fill.
```

With the default constants, the anaerobic PHB and phosphate release, the
glycogen and poly-P and most of the PHB consumption match the measurements
within their scatter. Kuba's acetate uptake matches with Meijer's lab-scale
constants for these reactors (dashed). The misses:

- the acetate uptake runs ahead of the measured one (by 15–29 % of the
  acetate fed), except at Smolders 8 d;
- after the phosphate is taken up, the aerobic PHB consumption slows too
  early, and the modelled ammonium rises where the measured one falls;
- the anaerobic phosphate release at Smolders 8 and 20 d is 10 % and 14 %
  low: the model releases 0.35 g P/g COD per acetate (Meijer's value at pH 7),
  Smolders measured 0.43;
- the aerobic phosphate uptake at Smolders 5 and 8 d (15 % and 11 %), the
  anoxic phosphate at Kuba 8 d (31 g P/m³ left against 1.0 measured) and the
  anoxic nitrate (peak 9.9 against 16.6 g N/m³ at 8 d).

## Calibration checks

A few of the model's own rate constants, fitted within their literature ranges
(dotted in the figures), reach every case, each value in range: the acetate
uptake rate qAc at Smolders 5 and 20 d (4.73 ± 0.04 and 5.60 ± 0.04 /d), the
aerobic qPHA, qGLY and qPP at Smolders 5, 8 and 20 d, and the anoxic qPP, ηNO
and qGLY at Kuba 8 and 14 d (qGLY weakly identified). The Kuba 14 d fit, on
phosphate, nitrate and PHB only, forms glycogen well above the measured
values.

## Limits

- The aerobic and anoxic phases need calibration to a given sludge.
- Not yet compared here with a full-scale plant.

## Sources

- Brdjanovic, D., van Loosdrecht, M.C.M., Versteeg, P., Hooijmans, C.M.,
  Alaerts, G.J. & Heijnen, J.J. (2000). Modeling COD, N and P removal in a
  full-scale WWTP Haarlem Waarderpolder. *Water Res.* 34(3), 846–858.
- Gernaey, K.V. et al. (2004). *Environ. Model. Softw.* 19(9), 763–783.
- Hauduc, H. et al. (2010). *Water Sci. Technol.* 61(4), 825–839.
- Kuba, T., Murnleitner, E., van Loosdrecht, M.C.M. & Heijnen, J.J. (1996). A
  metabolic model for biological phosphorus removal by denitrifying organisms.
  *Biotechnol. Bioeng.* 52(6), 685–695.
- Meijer, S.C.F. (2004). *Theoretical and practical aspects of modelling
  activated sludge processes.* PhD thesis, Delft University of Technology.
- Meijer, S.C.F., van Loosdrecht, M.C.M. & Heijnen, J.J. (2001). Metabolic
  modelling of full-scale biological nitrogen and phosphorus removing WWTP's.
  *Water Res.* 35(11), 2711–2723.
- Smolders, G.J.F., van der Meij, J., van Loosdrecht, M.C.M. & Heijnen, J.J.
  (1995). *Biotechnol. Bioeng.* 47(3), 277–287.
- van Veldhuizen, H.M., van Loosdrecht, M.C.M. & Heijnen, J.J. (1999).
  Modelling biological phosphorus and nitrogen removal in a full scale
  activated sludge process. *Water Res.* 33(16), 3459–3468.
