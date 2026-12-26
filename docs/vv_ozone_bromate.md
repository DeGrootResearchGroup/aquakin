# ozone_bromate

**Verified in part**: its elementary reactions rate by rate against von Gunten
& Hoigné's and its ozone decay against Staehelin & Hoigné's, the lumped ones in
their first step only. **Validated** on the laboratory batches its rate
constants came from: bromate over-predicted by about a fifth. Not for
low-bromide water, nor for a natural water without checking it.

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

One lumped reaction is known to be wrong. `OH_Br_oxidation` turns bromide into
HOBr with one OH radical, but HOBr is two electrons above bromide and the
radical takes one. Its rate, 1.1 × 10⁹ M⁻¹ s⁻¹, is that of the first step to a
bromine atom (Pinkernell & von Gunten 2001, Table 1, reaction 5). The atom then
reacts with ozone, on towards bromite and HOBr, or returns to bromide, and the
model has neither step. The other reactions balance. Correcting this step alone
raises bromate: the median of each Fig. 10 run below goes from 1.20 and 1.15 of
measured to 1.25, and the pilot runs under [Limits](#limits) rise by 8–24 %. So
it would not improve the agreement by itself.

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

Without the carbonate radicals, the shipped model reaches Fig. 10's run with
active OH radicals only with OH + Br⁻ at a tenth of its literature value. That
alone does not show that the radicals act, since correcting the bromide step
also closes the gap (0.90–1.00 of measured). The evidence for them is von
Gunten & Hoigné's Fig. 11: at pH 10.2, carbonate restores the bromate that an
OH scavenger had removed.

## Limits

- **No temperature dependence.** Each rate constant is the value its cited paper
  gives, used at every temperature: the model has no `T` condition and refuses
  one.
- **Not for low-bromide water**, by the pilot-plant runs of Krasner et al.
  (1993, Table 3), which von Gunten & Hoigné (1994) also modelled. A one-off
  comparison, not one of the validation tests:

  | Bromide, mg/L | Ozone dose, mg/L | Ozone exposure, mg/L min | Measured bromate, µg/L | Model, µg/L |
  |---|---|---|---|---|
  | 0.22 | 2 | 2.31 | 5 | 20 |
  | 0.22 | 3.5 | 4.05 (estimated) | 27 | 38 |
  | 2.09 | 2 | 2.98 | 56 | 44 |
  | 2.09 | 3.5 | 5.85 | 141 | 122 |
  | 3.72 | 3.5 | 5.57 | 120 | 171 |

  The 5 µg/L is at the method's reporting limit. The exposures are uncertain by
  up to about 2.5 times: these are the trapezoid from the full dose to the
  bromate sample at 3.1 min, and are probably high. With each contactor at its
  outlet residual instead, the model gives 7, 13, 20, 71 and 87 µg/L. One
  residual of the second run was not measured and is taken to fall as in the
  first. Inputs: influent bromide, pH 8, 2.07 mM `C_T` (from the alkalinity),
  `pKa_HOBr` 9 and no other OH scavenger.
- **Check it before using it for a natural water.** Organic matter both makes OH
  radicals from ozone and removes OH and carbonate radicals. The model has only
  a constant OH sink, `OH_scavenging`. For von Gunten & Hoigné's lake waters
  (1994, Fig. 12), run without organic matter, the median modelled bromate is
  0.68–1.19 of measured over the four waters (points read by eye from the
  figure; not a validation test).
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
- Krasner, S.W., Glaze, W.H., Weinberg, H.S., Daniel, P.A. & Najm, I.N. (1993).
  Formation and control of bromate during ozonation of waters containing
  bromide. *J. Am. Water Works Assoc.* 85(1), 73–81.
- Pinkernell, U. & von Gunten, U. (2001). Bromate minimization during
  ozonation: mechanistic considerations. *Environ. Sci. Technol.* 35(12),
  2525–2531.
- Staehelin, J. & Hoigné, J. (1982). Decomposition of ozone in water: rate of
  initiation by hydroxide ions and hydrogen peroxide. *Environ. Sci. Technol.*
  16(10), 676–681.
- Staehelin, J. & Hoigné, J. (1985). Decomposition of ozone in water in the
  presence of organic solutes acting as promoters and inhibitors of radical
  chain reactions. *Environ. Sci. Technol.* 19(12), 1206–1213.
- von Gunten, U. & Hoigné, J. (1994). Bromate formation during ozonation of
  bromide-containing waters: interaction of ozone and hydroxyl radical
  reactions. *Environ. Sci. Technol.* 28(7), 1234–1242.
