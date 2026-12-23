# Validation: nitrogen

How each shipped model of this family compares with published data. The
evidence levels, the summary tables and how to read the figures are on
[Model validation](model_validation.md).

## asm3_2step

**Evidence:** own source data (Kaelin et al., the model's source). The
nitrite-peak case runs the paper's batch-fit reduction factors, as the
paper's own figure does.

**Implemented as published?** Checked only through the data below.

**Does it describe the data?** The growth rates do, within twice Table 5's
scatter. With the paper's batch factors the nitrite peak does too (within
0.7 g N/m³); the default (pilot-plant) factors give a third of it or less.

```{figure} images/validation/asm3_2step_growth_rate.png
:alt: net growth rate of AOB and NOB against temperature, model against measured
:width: 100%

The default AOB sit 1.4–1.5 times above the measured points (about 1.6
standard deviations); the NOB 0.8–0.9 times.
```

```{figure} images/validation/asm3_2step_denitrification.png
:alt: nitrate and nitrite during denitrification, with acetate and without substrate, two parameter sets against measured
:width: 100%

The heterotroph concentration is not given, so it is fitted to the nitrate;
the nitrite, which that fit does not see, is the prediction.
```

**Source.** Kaelin, D., Manser, R., Rieger, L., Eugster, J., Rottermann, K. &
Siegrist, H. (2009). Extension of ASM3 for two-step nitrification and
denitrification and its calibration and validation with batch tests and pilot
scale data. *Water Res.* 43(6), 1680–1692.

## asm3_2step_anammox

**Evidence:** own source data. The stoichiometry is Strous et al.'s (1998)
reconciled one, and the oxygen inhibition constant was set from Strous et
al.'s (1997) panels.

**Implemented as published?** Checked only through the data below.

**Does it describe the data?** Yes: each conversion within two standard
deviations of the measured one, and no measurable nitrite removed at 0.5 % of
air saturation, as measured.

```{figure} images/validation/anammox_conversions.png
:alt: nitrite, nitrate, nitrogen gas and biomass per mole of ammonium, model against measured
:width: 100%

The measured ratios are before the paper's reconciliation; the model's
nitrite ratio, 1.33, is the reconciled one, 1.6 standard deviations above the
measured mean.
```

```{figure} images/validation/anammox_oxygen.png
:alt: nitrite and ammonium in a microaerobic and an anaerobic batch, model against measured
:width: 100%

The activity is fitted to the anaerobic panel B. Fitted to both panels, the
inhibition constant ends on the model's lower bound (0.001 g O₂/m³), with a
95 % upper limit of about 0.0022, the default.
```

**Sources.** Strous, M., Heijnen, J.J., Kuenen, J.G. & Jetten, M.S.M. (1998).
*Appl. Microbiol. Biotechnol.* 50(5), 589–596. Strous, M., van Gerven, E.,
Kuenen, J.G. & Jetten, M.S.M. (1997). *Appl. Environ. Microbiol.* 63(6),
2446–2448.

## asm3_2step_comammox

**Evidence:** own source data. The ammonium affinity is Kits et al.'s.

**Implemented as published?** The apparent K_m matches the paper's, which
shows the constant is on the paper's basis (total ammonium) in the right
units.

**Does it describe the data?** Not the rate: at 37 °C the model oxidizes
ammonium 5.6 times faster than measured, because its temperature correction,
meant for about 10–30 °C, has no optimum.

```{figure} images/validation/comammox_kinetics.png
:alt: ammonium oxidation rate against total ammonium, shipped defaults and a fit against measured
:width: 85%

A calibration check reaches the data as closely as Kits et al.'s own curve
only with µ_CMX at 0.078 /d, below the literature range of 0.15–0.69 /d;
held to that range, it misses by 45 µM/h.
```

**Source.** Kits, K.D., Sedlacek, C.J., Lebedeva, E.V. et al. (2017). Kinetic
analysis of a complete nitrifier reveals an oligotrophic lifestyle. *Nature*
549(7671), 269–272.

## asmn_n2o, asm3_2step_n2o and asm3_2step_n2o_nhx

**Evidence:** own source data for the Pocquet tests, whose data the N₂O
constants were fitted to; independent data, which they miss.

**Implemented as published?** They reproduce Pocquet et al.'s emission
factors with Pocquet's constants: the slope against HNO₂ within 15 % and the
highest-nitrite factor within 20 %. `asmn_n2o`'s ammonia oxidation follows
ASMN's own rate law (process R9), not Pocquet's.

**Does it describe the data?** Only near Pocquet's conditions. At the two
lowest nitrite levels all three give 0.8–1.0 % against 0.12–0.16 % measured,
as Pocquet's own model does.

```{figure} images/validation/n2o_emission_factor.png
:alt: N2O emission factor against HNO2, three models against measured
:width: 85%
```

The models give a third of the measured NO emissions (`asmn_n2o` a fifth).
Fitted to the NO, two constants reach it, but the N₂O then falls about 30 %
short at high nitrite, and freeing more drives them to their bounds:
calibration cannot match the NO and the N₂O together. On independent data the
three models miss (see the [model catalogue](model_catalog.md)):

- Peng et al. (2014), 22.5 °C, DO 0.2–3 g O₂/m³: 2.4–6.4 times below the
  measured 2.4–10.6 %;
- Peng et al. (2015), nitrite 3–50 g N/m³: a third to twice measured, rising
  7–8 times with nitrite against about twice measured;
- Law et al. (2013), 33 °C, nitrite up to 1000 g N/m³: 53–67 % against about
  1 % measured.

Away from Pocquet's conditions, fit the N₂O constants to the plant's own data.

**Source.** Pocquet, M., Wu, Z., Queinnec, I. & Sperandio, M. (2016). A two
pathway model for N₂O emissions by ammonium oxidizing bacteria supported by the
NO/N₂O variation. *Water Res.* 88, 948–959.
