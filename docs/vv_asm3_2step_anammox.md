# asm3_2step_anammox

**Verified in part**: its inherited processes rate by rate, and the anammox
stoichiometry against Strous et al.'s; its rate has no published form.
**Validated** on the enrichment data its stoichiometry and oxygen inhibition
came from.

[`asm3_2step`](vv_asm3_2step.md) with anammox bacteria, which oxidize ammonium
with nitrite to nitrogen gas. Part of
[Verification and validation](model_validation.md).

## What it is for

The anammox conversion and its inhibition by oxygen, alongside two-step
nitrification, for example in partial nitritation–anammox.

## Verification

The processes inherited from `asm3_2step` agree to round-off with the
transcription of Kaelin et al. (2009). The anammox process has no published
rate expression, only constants; its stoichiometry is compared with Strous et
al.'s (1998) reconciled one,

1 NH₄⁺ + 1.32 NO₂⁻ + 0.066 HCO₃⁻ + 0.13 H⁺ → 1.02 N₂ + 0.26 NO₃⁻ + 0.066 CH₂O₀.₅N₀.₁₅ + 2.03 H₂O,

to the decimals the paper gives, and the biomass yield to the paper's
± 0.01 C-mol/mol.

## Validation

### In the literature

We have found no published comparison of this combination (ASM3 two-step
nitrification with anammox) with measurements. Its anammox constants come from
Strous et al.'s enrichment studies.

### In aquakin

On **own source** data, Strous et al.'s enrichment: each conversion within two
standard deviations of the measured one (Strous et al. 1998), and no
measurable nitrite removed at 0.5 % of air saturation, as measured (Strous et
al. 1997).

```{figure} images/validation/anammox_conversions.png
:alt: nitrite, nitrate, nitrogen gas and biomass per mole of ammonium, model against measured
:width: 100%

The measured ratios are before the paper's reconciliation; the model's
nitrite ratio, 1.33, is the reconciled one, 1.6 standard deviations above the
measured mean.
```

## Calibration checks

```{figure} images/validation/anammox_oxygen.png
:alt: nitrite and ammonium in a microaerobic and an anaerobic batch, model against measured
:width: 100%

The activity is fitted to the anaerobic panel B. Fitted to both panels, the
inhibition constant ends on the model's lower bound (0.001 g O₂/m³), with a
95 % upper limit of about 0.0023; the default is 0.002.
```

## Limits

- Tested on an enrichment at 32–33 °C only.
- The oxygen inhibition constant is bounded by the data, not determined.

## Sources

- Kaelin, D. et al. (2009). *Water Res.* 43(6), 1680–1692.
- Strous, M., Heijnen, J.J., Kuenen, J.G. & Jetten, M.S.M. (1998). The
  sequencing batch reactor as a powerful tool for the study of slowly growing
  anaerobic ammonium-oxidizing microorganisms. *Appl. Microbiol. Biotechnol.*
  50(5), 589–596.
- Strous, M., van Gerven, E., Kuenen, J.G. & Jetten, M.S.M. (1997). Effects of
  aerobic and microaerobic conditions on anaerobic ammonium-oxidizing (anammox)
  sludge. *Appl. Environ. Microbiol.* 63(6), 2446–2448.
