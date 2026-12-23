# asm2d_chemp

**Verified in part**: rate by rate against ASM2d's and the precipitation
framework's published equations (the precipitation at 25 °C only), and against
the closed form for strengite and Fe(OH)₃ coexisting. **Compared with
measurements, and missed:** its chemistry lacks the adsorption that sets
residual phosphate at neutral pH.

ASM2d with chemical phosphorus removal by ferric dosing in the generalized
precipitation framework (Kazadi Mbamba et al. 2015), in place of ASM2d's
empirical metal-hydroxide precipitation. Part of
[Verification and validation](model_validation.md).

## What it is for

Biological nutrient removal with ferric dosing, where the question is which
minerals form. Not for the residual phosphate a dosed plant reaches at neutral
pH.

## Verification

Every process rate, coefficient and dC/dt agrees with independent
transcriptions of ASM2d (Henze et al. 2000) and of the precipitation framework
(Kazadi Mbamba et al. 2015a, b), written before the model file was read; the
precipitation is checked at 25 °C only. No paper publishes this combination,
and the ferric minerals' rate constants name no source, so what is checked is
the equations, not those constants.

On the line where strengite and Fe(OH)₃ coexist, which the published
solubility products and acid constants give in closed form at 25 °C, both
saturation indices are within 0.07 of zero at pH 4–7, the shift the model's
own acid constants give. This cannot test the solubility products themselves,
which the closed form shares with the model. Its ASM2d part is `asm2d`'s: see
[asm2d](vv_asm2d.md).

```{figure} images/validation/asm2d_chemp_saturation.png
:alt: strengite and Fe(OH)3 saturation indices of asm2d_chemp on the coexistence line against pH
:width: 85%
```

## Validation

### In the literature

The nearest published comparison is Kazadi Mbamba et al. (2019): a
plant-wide model with ASM2d biology and iron precipitation, including
adsorption and co-precipitation on hydrous ferric oxide, put simulated
phosphorus within 5–10 % of the measured in an iron-dosed pilot plant. This
model lacks that adsorption, so its chemistry has the limits of the
[metal-phosphate models](vv_precipitation_metal_phosphate.md): Smith et al.
(2008) found that FePO₄(s) does not form above pH 5.

### In aquakin

Run without biomass against the ferric chemical-P experiments of Szabó et al.
(2008), at 20 °C, its residual phosphate misses: 1.35–368 times measured over
17 jar tests (median 28), 4.00 against about 0.6 mg P/L in the Fe/P 1.4, pH 6.8
jar, under 0.001 against 0.62 in continuous system A and 1.63 against 0.50 in
system B. These numbers come from a one-off comparison; it is not yet one of
the validation tests, so it is not rerun on each change.

## Calibration checks

None.

## Limits

- No adsorption onto hydrous ferric oxide, so not for residual phosphate at
  neutral pH.

## Sources

- Batstone, D. & Flores-Alsina, X. (2022). *Generalised Physicochemical Model
  (PCM) for Wastewater Processes.* IWA Publishing, Table 3.3.
- Henze, M. et al. (2000). *Activated Sludge Models ASM1, ASM2, ASM2d and
  ASM3.* IWA Scientific and Technical Report No. 9.
- Kazadi Mbamba, C., Batstone, D.J., Flores-Alsina, X. & Tait, S. (2015). A
  generalised chemical precipitation modelling approach in wastewater treatment
  applied to calcite. *Water Res.* 68, 342–353.
- Kazadi Mbamba, C., Lindblom, E., Flores-Alsina, X., Tait, S., Anderson, S.,
  Saagi, R., Batstone, D.J., Gernaey, K.V. & Jeppsson, U. (2019). Plant-wide
  model-based analysis of iron dosage strategies for chemical phosphorus
  removal in wastewater treatment systems. *Water Res.* 155, 12–25.
- Smith, S., Takács, I., Murthy, S., Daigger, G.T. & Szabó, A. (2008). *Water
  Environ. Res.* 80(5), 428–438.
- Szabó, A. et al. (2008). *Water Environ. Res.* 80(5), 407–416.
