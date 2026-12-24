# precipitation_struvite_calcite

**Verified in part**: rate by rate against the published rate law (at 25 °C),
and for struvite's solubility against MINTEQA2, with and without ion pairs.
**Validated** for calcite on the titrations its rate constant was fitted to.

Struvite and calcite precipitation in the generalized precipitation framework
of Kazadi Mbamba et al. (2015a), with calcium and magnesium ion pairs. Part of
[Verification and validation](model_validation.md).

## What it is for

Struvite and calcite formation in digester liquors and dosed streams: whether
they saturate, and how fast they precipitate.

## Verification

Every process rate, coefficient and dC/dt agrees with an independent
transcription of Kazadi Mbamba et al.'s rate law, written before the model
file was read, at 25 °C only. Not yet checked against a source that
prints them: the enthalpies of the acid–base constants.

Struvite's conditional solubility product against Ohlinger et al.'s (1998)
MINTEQA2 calculation at an ionic strength of 0.1 M: at trace totals, where the
ion pairs hold too little to matter, the model is within 0.07 pPs of their
curve without complexes; at the totals that saturate struvite, where the pairs
act, it is 0.06–0.08 pPs above their curve with complexes. Both are within the
0.11 that the digitizing, the published pKso and the phosphate pKa allow.

```{figure} images/validation/precipitation_struvite_solubility.png
:alt: struvite conditional solubility product against pH, model against MINTEQA2
:width: 100%
```

The calcium ion pairs' constants are Hauduc et al.'s (2015), the magnesium
ones Ohlinger et al.'s (1998, Table 1).

## Validation

### In the literature

Kazadi Mbamba et al. (2015a) fitted the calcite rate constant to three pH
titrations, seeded and unseeded, and (2015b) applied the same framework to
several minerals, struvite and calcite among them, in titrations and aeration
tests on synthetic wastewater and digestates, fitting their rate constants.

### In aquakin

On **own source** data, the three calcite titrations the rate constant was
fitted to: with the paper's constant, the calcium over the three titrations is
within the 95 % bound of the paper's own fit, and falls at the measured times.
The model takes it down to about 0.4 g/m³ where the measurements level off at
0.8–2.4 g/m³. Struvite is not compared with measurements here.

```{figure} images/validation/precipitation_calcite_titrations.png
:alt: dissolved calcium over three titrations, model against measured
:width: 100%
```

## Calibration checks

None.

## Limits

- The residual calcium after calcite precipitation is lower than measured.
- Struvite's rate is not tested against measurements here.

## Sources

- Hauduc, H. et al. (2015). A dynamic physicochemical model for chemical
  phosphorus removal. *Water Res.* 73, 157–170.
- Kazadi Mbamba, C., Batstone, D.J., Flores-Alsina, X. & Tait, S. (2015a). A
  generalised chemical precipitation modelling approach in wastewater treatment
  applied to calcite. *Water Res.* 68, 342–353.
- Kazadi Mbamba, C., Tait, S., Flores-Alsina, X. & Batstone, D.J. (2015b). A
  systematic study of multiple minerals precipitation modelling in wastewater
  treatment. *Water Res.* 85, 359–370.
- Ohlinger, K.N., Young, T.M. & Schroeder, E.D. (1998). Predicting struvite
  formation in digestion. *Water Res.* 32(12), 3607–3614.
