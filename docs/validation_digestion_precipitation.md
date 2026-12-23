# Validation: digestion and precipitation

How each shipped model of this family compares with published data. The
evidence levels, the summary tables and how to read the figures are on
[Model validation](model_validation.md).

## adm1

**Evidence:** benchmark only. It is compared with the IWA BSM2 digester's
published reference results, not with measurements, so it has no figure here.

**Implemented as published?** Yes, to the benchmark's own precision: alone, as
the BSM2 digester, its steady state is within 0.3 %; inside the whole BSM2
plant (with `asm1`, see [activated sludge](validation_activated_sludge.md)),
the digester is within 0.5 % and its methane within 0.2 %.

**Source.** Rosen, C. & Jeppsson, U. (2006). *Aspects on ADM1 implementation
within the BSM2 framework.* Lund University. Gernaey, K.V. et al. (2014).
*Benchmarking of Control Strategies for Wastewater Treatment Plants.* IWA
Scientific and Technical Report No. 23.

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

**Does it describe the data?** No, at neutral pH. Against the ferric
chemical-P experiments of Szabó et al. (2008), at 20 °C, the residual
phosphate (mg P/L) is:

| Model | 17 jar tests, 11 min: model / measured | Fe/P 1.4, pH 6.8 jar, 20.5 min (measured about 0.6) | System A (0.62) | System B (0.50) |
|---|---|---|---|---|
| `precipitation_metal_phosphate` | 0.02–2.6, a factor of 4.3 (RMS of the log ratio) | 0.094 | 0.069 | 1.17 |
| `_bounded` | 1.3–370, median 28 | 3.95 | 0.079 | 1.66 |
| `asm2d_chemp` (no biomass) | 1.35–368, median 28 | 4.00 | < 0.001 | 1.63 |

The error has no fixed sign: too much removal at short contact, too little
with recycled sludge. Measured residual phosphate at neutral pH is set by
adsorption onto hydrous ferric oxide, which these models do not have (see the
[model catalogue](model_catalog.md)). `_equilibrium`, at Fe/P 1.4 and 4 mg
P/L, leaves 0.047 at pH 6.0 rising to 0.82 at pH 7.0 and 4.0 (no removal) at
pH 7.5. These numbers come from a comparison run for #1718, with Szabó's jar
figures digitized; it is not yet one of the validation tests.

**Sources.** Batstone, D. & Flores-Alsina, X. (2022). *The PCM report.* IWA
Publishing, Table 3.3. Szabó, A., Takács, I., Murthy, S., Daigger, G.T.,
Licskó, I. & Smith, S. (2008). Significance of design and operational
variables in chemical phosphorus removal. *Water Environ. Res.* 80(5),
407–416.

## precipitation_struvite_calcite

**Evidence:** own source data for calcite (the rate constant is Kazadi Mbamba
et al.'s fit to these titrations); benchmark only for struvite (another
program's calculation).

**Implemented as published?** Yes for calcite: at the paper's fitted rate
constant, the calcium over the three titrations is within the 95 % bound of
the paper's own fit. Struvite's solubility matches MINTEQA2's, with and
without the magnesium and calcium ion pairs the model carries, below.

**Does it describe the data?** The calcium falls at the measured times; the
model takes it down to about 0.4 g/m³ where the measurements level off at
0.8–2.4 g/m³.

```{figure} images/validation/precipitation_calcite_titrations.png
:alt: dissolved calcium over three titrations, model against measured
:width: 100%
```

```{figure} images/validation/precipitation_struvite_solubility.png
:alt: struvite conditional solubility product against pH, model against MINTEQA2
:width: 85%

The reference is MINTEQA2 at an ionic strength of 0.1 M. At trace totals the
ion pairs hold too little to matter, and the model is within 0.07 pPs of the
curve without complexes; at the totals that saturate struvite they do, and it
is 0.06–0.08 pPs above the curve with them. Both are within the 0.11 that the
digitizing, the published pKso and the phosphate pKa allow.
```

**Sources.** Kazadi Mbamba, C., Batstone, D.J., Flores-Alsina, X. & Tait, S.
(2015). *Water Res.* 68, 342–353. Hauduc, H. et al. (2015). *Water Res.* 73,
157–170 (the calcium ion pairs). Ohlinger, K.N., Young, T.M. & Schroeder, E.D.
(1998). Predicting struvite formation in digestion. *Water Res.* 32(12),
3607–3614.
