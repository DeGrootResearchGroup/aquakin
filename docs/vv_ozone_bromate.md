# ozone_bromate

**Verified in part**: its elementary reactions rate by rate against von Gunten
& Hoigné's and its ozone decay against Staehelin & Hoigné's, the lumped ones in
their first step only. **Validated** on the laboratory batches its rate
constants came from: bromate over-predicted by about a fifth. Not for
low-bromide water.

Ozonation of bromide-containing water: the molecular-ozone and hydroxyl-radical
pathways to hypobromous acid and bromate, the ozone decay of Staehelin &
Hoigné (1985) and carbonate scavenging. Part of
[Verification and validation](model_validation.md).

## What it is for

Bromate formation and ozone decay during ozonation, in waters at pH 5–8.5.

## Verification

Each of the model's reactions that is one of von Gunten & Hoigné's (1994,
Tables 1 and 2) agrees with it, rate as mass action and stoichiometry in the
bromine species, at several pH, from a transcription written before the
model's reactions were read; the OH + carbonate constants are checked against
Buxton et al. (1988). The hydroxide-catalyzed ozone decay is checked against
Staehelin & Hoigné: each initiation consumes 3 ozone and forms 2 OH radicals
(1985), and the ozone loss is the 175 × 10^(pH−14) per second they measured
on the pH scale (1982), so `k_dec` is 175/3 = 58.3 M⁻¹ s⁻¹. Partial: the
lumped reactions are checked only in their first step's rate.

## Validation

### In the literature

von Gunten & Hoigné (1994) compared their mechanism with bromate measured
against ozone exposure in their own batch experiments, the data used here.

### In aquakin

On **own source** data (the rate constants come from these papers), bromate is
over-predicted by about a sixth to a fifth, within the bounds the data allow;
the ozone decay is under-predicted almost throughout, and beyond the papers'
±20 % at pH 5.5–6.7.

```{figure} images/validation/ozone_bromate_ozone_decay.png
:alt: steady-state ozone decay constant against pH, model against measured
:width: 85%

Haag & Hoigné (1983): every row is within 0.69–1.01 of the measured decay
constant (median 0.86), 0.69–0.76 at pH 5.5–6.7.
```

```{figure} images/validation/ozone_bromate_bromate.png
:alt: bromate against ozone exposure, two runs, model against measured
:width: 100%

von Gunten & Hoigné (1994), with their HOBr pKa of 9 for these
low-ionic-strength waters (the default 8.8 follows Haag & Hoigné's buffers):
bromate is 1.10–1.34 of measured (median 1.20) with the OH radicals scavenged,
and 1.11–1.27 (median 1.15) with them active and the carbonate radicals they
make. Given as the carbonate total instead of a pure OH sink, the carbonate
raises the scavenged run to 1.32–1.85: probably the superoxide that the
scavenger's radicals make, which the model does not have.
```

## Calibration checks

```{figure} images/validation/ozone_bromate_haag_calibration.png
:alt: bromate and HOBr against time, shipped defaults and a fitted k_red against measured
:width: 100%

Haag & Hoigné's Fig. 4. The default k_red of 330 gives 0.89–1.28 of the
measured bromate. Fitted within the paper's own spread (280–430), it goes to
428, and the run then holds 10–14 µM more HOBr than measured. The measured run
loses about 17 µM more HOBr than its bromate accounts for, so the miss is in
the data's bromine balance.
```

## Limits

- Not for low-bromide water: for von Gunten & Hoigné's pilot run at 0.22 mg/L
  bromide it gives about 20 µg/L bromate against the 5 µg/L measured (a
  one-off comparison, not one of the validation tests).
- Bromate is over-predicted by about a fifth even at the batches' own
  conditions.
- The ozone decay is under-predicted at pH 5.5–6.7.
- Not for waters far from pH 5–8.5.

## Sources

- Buxton, G.V., Greenstock, C.L., Helman, W.P. & Ross, A.B. (1988). Critical
  review of rate constants for reactions of hydrated electrons, hydrogen atoms
  and hydroxyl radicals in aqueous solution. *J. Phys. Chem. Ref. Data* 17(2),
  513–886.
- Haag, W.R. & Hoigné, J. (1983). Ozonation of bromide-containing waters:
  kinetics of formation of hypobromous acid and bromate. *Environ. Sci.
  Technol.* 17(5), 261–267.
- Staehelin, J. & Hoigné, J. (1982). Decomposition of ozone in water: rate of
  initiation by hydroxide ions and hydrogen peroxide. *Environ. Sci. Technol.*
  16(10), 676–681.
- Staehelin, J. & Hoigné, J. (1985). Decomposition of ozone in water in the
  presence of organic solutes acting as promoters and inhibitors of radical
  chain reactions. *Environ. Sci. Technol.* 19(12), 1206–1213.
- von Gunten, U. & Hoigné, J. (1994). Bromate formation during ozonation of
  bromide-containing waters: interaction of ozone and hydroxyl radical
  reactions. *Environ. Sci. Technol.* 28(7), 1234–1242.
