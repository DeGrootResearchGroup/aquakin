# asm3_2step

**Verified** rate by rate against Kaelin et al.'s published equations.
**Validated in the literature** on its authors' pilot plant; here, on the
batch tests its growth rates and reduction factors came from.

ASM3 extended for two-step nitrification and denitrification (Kaelin et al.
2009): nitrite as an intermediate, ammonium- and nitrite-oxidizing bacteria in
place of ASM3's single nitrifier. Part of
[Verification and validation](model_validation.md).

## What it is for

Nitrite in activated sludge: its build-up during nitrification and
denitrification, and the balance of ammonium and nitrite oxidizers. Not for
short sludge ages above 20 °C without calibration.

## Verification

Every process rate, stoichiometric coefficient and species' dC/dt agrees to
round-off with an independent transcription of Kaelin et al. (2009), written
from the paper before the model file was read. Three differences are
deliberate: the alkalinity in kmol/m³ (the paper's mol/m³); temperature
factors written to six decimals; and the storage products' aerobic
respiration follows temperature as the heterotrophs' decay does, as in Koch et
al.'s (2000) set that the paper cites for it, where the paper's table gives it
no temperature coefficient (at 10 °C the model's rate is 0.50 times the
printed table's).

## Validation

### In the literature

Kaelin et al. (2009) calibrated the model on batch tests and two operating
periods of the Eawag pilot plant (A and C) and compared it, with the
calibrated constants, with two further periods (B and D) of on-line ammonium,
nitrate, nitrite and oxygen measurements (their Figs 8 and 9). The pilot
layout is not published, so those periods cannot be rerun here.

### In aquakin

On **own source** data, Kaelin et al.'s batch tests:

- the net growth rates of the ammonium and nitrite oxidizers from 8 to 30 °C
  are within twice Table 5's scatter: the default AOB sit 1.4–1.5 times above
  the measured points (about 1.6 standard deviations), the NOB 0.8–0.9 times;
- with the paper's batch-fit reduction factors, the nitrite peak during
  denitrification is within 0.7 g N/m³; the shipped (pilot-plant) factors
  give a third of it or less.

```{figure} images/validation/asm3_2step_growth_rate.png
:alt: net growth rate of AOB and NOB against temperature, model against measured
:width: 100%
```

```{figure} images/validation/asm3_2step_denitrification.png
:alt: nitrate and nitrite during denitrification, with acetate and without substrate, two parameter sets against measured
:width: 100%

The heterotroph concentration is not given, so it is fitted to the nitrate;
the nitrite, which that fit does not see, is the prediction.
```

## Calibration checks

None beyond the fitted heterotroph concentration above.

## Limits

- The shipped reduction factors are the pilot plant's; the batch nitrite peak
  needs the paper's batch factors.
- The AOB grow faster than the batch tests measured; above 20 °C at short
  sludge ages, calibrate the growth rates.

## Sources

- Kaelin, D., Manser, R., Rieger, L., Eugster, J., Rottermann, K. & Siegrist,
  H. (2009). Extension of ASM3 for two-step nitrification and denitrification
  and its calibration and validation with batch tests and pilot scale data.
  *Water Res.* 43(6), 1680–1692.
- Koch, G., Kühni, M., Gujer, W. & Siegrist, H. (2000). *Water Res.* 34(14),
  3580–3590.
