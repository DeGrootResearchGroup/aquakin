# asm2d_tud

**Verified** rate by rate against the TUD model's published equations.
**Validated in the literature** at full scale by its authors; here, on the
laboratory cycles its stoichiometry came from, and at the Hardenberg plant
with the authors' constants (the defaults meet 2 of 9 measured quantities). At
the Holten plant it does not nitrify, with the defaults or the paper's set.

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
- one acetate and one ammonium affinity shared by heterotrophs and PAO, where
  the thesis lists each twice with one value;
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

**At full scale, WWTP Hardenberg** (Meijer et al. 2001, Table 3: zone averages
over a 60-hour campaign), at steady state on the averaged inputs, 17.6 °C, the
waste flow holding the aerated carrousel's solids at the measured 4693 g
COD/m³. **Own source** data for the authors' constants: they calibrated K_O2,
g_PP, the nitrifiers' phosphate affinity and two recycle flows on these same
averages, so with their constants this reproduces a calibrated fit rather than
predicting. The shipped equations are Meijer's 2004 revision, not the 2001
model, so this checks the shipped model against the plant's data; it does not
replicate the paper's simulation.

The paper's model influent carries 11.3 g P/m³ with the shipped organic
phosphorus contents, against the measured 8.4; the contents are set to 0.0038
g P/g COD to match the measured total, an inference rather than a published
value. A comparison counts only if its band, the measured average ± one
standard deviation or the simulated value ± 20 % (5 % for solids, 10 % for
total phosphorus, at least 0.2 g/m³), does not reach zero.

| Constants, against | Informative | Pass | Miss |
|---|---|---|---|
| Table 7's (the rest shipped), the authors' simulation | 16 | 15 | R3 phosphate 0.85 against 1.2 (band 0.96–1.44) g P/m³ |
| Table 7's, the measurements | 9 | 8 | waste sludge total P 289 against 268 ± 17 g P/m³ |
| The paper's whole published set, the simulation | 16 | 13 | R2 phosphate 9.4, R3 phosphate 1.54, R3 nitrate 2.64 |
| The whole published set, the measurements | 9 | 8 | R2 nitrate 0.37 against 0.2 ± 0.1 g N/m³ |
| Defaults, the measurements | 9 | 2 | the seven below |

With the default constants, denitrification is too low and phosphate is taken
up too early. Each miss, and what closes it among the recorded runs:

- nitrate: effluent 5.9 against 3.2 ± 0.5 g N/m³, R4 5.9 against 2.8 ± 1.6,
  R2 0.87 against 0.2 ± 0.1; closed by the authors' K_O2 and g_PP
  together (2.8, 2.8, 0.14);
- phosphate: R1 17.4 against 24 ± 5 g P/m³, R2 2.8 against 7.4 ± 3.9; closed
  the same way (20.1, 5.4);
- R4 total phosphorus 164 against 155 ± 6: closed only with the authors'
  storage rates as well (161);
- waste sludge total phosphorus 294 against 268 ± 17: closed by the whole
  published set (281), not by Table 7's constants alone (289).

The nitrifiers' phosphate affinity `KP_A` equals the heterotrophs' `KP_H`
(0.01 g P/m³) by default; with the aerated phosphate near 0.01–0.04 g P/m³ the
nitrifiers are phosphate-limited: the authors' 0.001 for `KP_A` alone lowers
the effluent ammonium from 0.60 to 0.31 g N/m³.

```{figure} images/validation/asm2d_tud_hardenberg.png
:alt: model over measured average for nine Hardenberg quantities, shipped defaults and the authors' constants, with the measured band
:width: 95%

The nine quantities whose measured band does not reach zero, each as model
over measured average; grey is the measured average ± one standard deviation.
```

**At full scale, WWTP Holten** (van Veldhuizen et al. 1999: two days of
sampling in November 1995, at 12 °C, the zone ends of their Fig. 3 and their
calibrated simulation, Table 8), at steady state on the averaged inputs with
the mixed liquor held at the measured 6.5 g/L: the model **does not nitrify**,
a recorded finding rather than a validation.

The paper gives the influent's total nitrogen (Kjeldahl N, 51 g N/m³) and total
phosphorus (7.3 g P/m³), not how its simulation divided them, so three influents
are run:

- *measured totals*: all of it as ammonium and phosphate, the organics with none;
  judged against the measurements;
- *as the authors' simulation appears to have used*: the same with the organics'
  nitrogen and phosphorus on top; compared with their simulation. This one is
  **inferred** from their Fig. 3 and is not published: it carries about 11.5 g
  P/m³ where they measured 7.3;
- *by the characterization guideline* they cite: the organics' share taken out
  of the totals (ammonium 37, phosphate 3.1). Until December 2026 only this one
  was run.

| Influent | Constants | Aerobic NH₄ (measured 0) | Aerobic NO₃ (measured 14.3) | Within the measured bands |
|---|---|---|---|---|
| Measured totals | the paper's | 43.0 | 0.01 | 0 of 7 |
| Measured totals | defaults | 45.8 | 0.01 | 0 of 7 |
| Authors' simulation (inferred) | the paper's | 54.1 | 0.10 | 0 of 7; 0 of 9 of the simulation |
| Guideline | the paper's | 41.1 | 0.01 | 0 of 7 |
| Guideline | defaults | 43.0 | 0.01 | 0 of 7 |

In every case the aerated phosphate falls to 0.002–0.006 g P/m³, below the 0.01
at which the nitrifiers' growth is limited, and they wash out. The simulated
sludge age is about 24 d; the paper's "about 50 d" looks unreachable at the
6.5 g/L held, so nothing was tuned to it.

## Why it does not nitrify at Holten: a diagnosis after the fact

These runs were chosen after the results above were known. They are neither
verification nor validation, and change no verdict.

- **The glycogen formation rate matters most.** This model follows Meijer's
  (2004) revision, where the rate is proportional to the stored PHA fraction.
  The 1999 paper's own rate uses that fraction to the power 2/3. With the 1999
  form, the paper's constants *and* the inferred influent, the plant nitrifies:
  aerobic nitrate is 13.6 g N/m³, and 4 of the 9 simulated and 4 of the 7
  measured quantities are within their bands. Neither change does it alone, and
  the 1999 form does not nitrify on the measured totals.
- With all the 1999 rate forms and the paper's inhibition constant, 6 of 9 and 5
  of 7 are within their bands.
- **It depends on a disputed constant.** The paper and Meijer et al. (2001) print
  1.09 for the glycogen formation rate; Brdjanovic et al. (2000) say the Holten
  study used 0.45. At 0.45 the plant does not nitrify.
- With the nitrifiers' phosphate affinity `KP_A` at 0.001 g P/m³ (Meijer et al.'s
  2001 value at Hardenberg), the model nitrifies on all three influents and 3 or
  4 of the 7 measured quantities are within their bands.

## Calibration checks

A few of the model's own rate constants, fitted within their literature ranges
(dotted in the figures), reach every case, each value in range: the acetate
uptake rate qAc at Smolders 5 and 20 d (4.73 ± 0.32 and 5.60 ± 0.28 /d, one
standard deviation), the aerobic qPHA, qGLY and qPP at Smolders 5, 8 and 20 d,
and the anoxic qPP, ηNO and qGLY at Kuba 8 and 14 d (qGLY weakly identified at
8 d, 1.2 ± 0.5 /d). The acetate fits have only 5 and 3 samples, so their 95 %
intervals are wider than two standard deviations: 3.8–5.6 and 4.4–6.8 /d. The
Kuba 14 d fit, on phosphate, nitrate and PHB only, forms glycogen well above the
measured values.

## Limits

- The aerobic and anoxic phases need calibration to a given sludge.
- Poly-P storage and glycogen formation are limited, as published, by
  (f_max − f)/(K_f + f_max − f), with f the stored fraction (`XPP/XPAO`,
  `XGLY/XPAO`). Past its maximum (0.35 and 0.5 at the defaults) the process runs
  backwards; at f_max + K_f (0.36 and 0.51) the term has a pole; above it the
  process runs forward with no cap. A state past the maximum is not one the
  model is meant to reach. A plant that mixes streams from both sides of a
  pole can stop with a `StepCollapseError`, and a steady solver that returns a
  state past a maximum warns with a `StoreLimitWarning`.
- At full scale (Hardenberg), the defaults under-denitrify and take up
  phosphate too early; the authors' constants for that plant close it.
- Where biological phosphorus removal takes the aerated phosphate below about
  0.01 g P/m³, the nitrifiers' growth is phosphate-limited and they can wash
  out: ammonium leaves the aerated zone unnitrified while the aerated
  phosphate sits near zero, and the nitrifier biomass `XA` falls towards
  zero. Meijer et al. (2001) lowered the nitrifiers' affinity alone to 0.001
  for this; set `KP_A` to do the same without changing the heterotrophs'
  `KP_H`. At Holten it does not nitrify with the default `KP_A`, with the
  defaults or the paper's own set: check nitrification before relying on it
  at a plant with low aerated phosphate.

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
