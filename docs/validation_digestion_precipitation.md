# Validation: digestion and precipitation

How each shipped model of this family compares with published data. The
evidence levels, the summary tables and how to read the figures are on
[Model validation](model_validation.md).

## asm2d_chemp and the metal-phosphate models

**Evidence:** not validated. No published measurements of these four models'
chemistry are tested yet.

**Implemented as published?** Partly: on the line where strengite and
Fe(OH)₃ coexist, which the published solubility products and acid constants
give in closed form at 25 °C, the models' phosphate speciation, activity
corrections and equilibrium solve agree with it. This cannot test the
solubility products themselves, which the closed form shares with the models.

```{figure} images/validation/asm2d_chemp_saturation.png
:alt: strengite and Fe(OH)3 saturation indices of asm2d_chemp on the coexistence line against pH
:width: 85%

On the line, both saturation indices are within 0.07 of zero at pH 4–7, the
shift the model's own acid constants give.
```

```{figure} images/validation/precipitation_coexistence.png
:alt: dissolved phosphate against pH on the coexistence line, three precipitation models against the closed form
:width: 85%

The equilibrium model is on the line at pH 4–7, and the kinetic and bounded
models relax onto it at pH 5 and 7, within 0.07 in log P. The bounded model's
solve at pH 5 can stall on some machines (#1660).
```

**Does it describe the data?** Not tested. Measured residual phosphate at
neutral pH is set by adsorption onto hydrous ferric oxide, which these models
do not have (see the [model catalogue](model_catalog.md)).

**Source.** Batstone, D. & Flores-Alsina, X. (2022). *The PCM report.* IWA
Publishing, Table 3.3.

## precipitation_struvite_calcite

**Evidence:** own source data for calcite (the rate constant is Kazadi Mbamba
et al.'s fit to these titrations); benchmark only for struvite (another
program's calculation).

**Implemented as published?** Yes for calcite: at the paper's fitted rate
constant, the calcium over the three titrations is within the 95 % bound of
the paper's own fit. Struvite's solubility matches MINTEQA2's, below.

**Does it describe the data?** The calcium falls at the measured times; the
model takes it to zero where the measurements level off at 0.8–2.4 g/m³.

```{figure} images/validation/precipitation_calcite_titrations.png
:alt: dissolved calcium over three titrations, model against measured
:width: 100%
```

```{figure} images/validation/precipitation_struvite_solubility.png
:alt: struvite conditional solubility product against pH, model against MINTEQA2
:width: 85%

The reference is MINTEQA2 at an ionic strength of 0.1 M without
magnesium-phosphate complexes, the chemistry this model has. The model is
within 0.11 pPs at every pH.
```

**Sources.** Kazadi Mbamba, C., Batstone, D.J., Flores-Alsina, X. & Tait, S.
(2015). *Water Res.* 68, 342–353. Ohlinger, K.N., Young, T.M. & Schroeder, E.D.
(1998). Predicting struvite formation in digestion. *Water Res.* 32(12),
3607–3614.
