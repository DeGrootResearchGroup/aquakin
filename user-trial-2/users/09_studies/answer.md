# Recommendation: kLa 50 /d with 45 m3/d waste (RAS 2400 m3/d)
None of the 12 requested settings meets TN 18 mg N/L. All meet ammonia 2 easily. The recommended air is just below the requested range.
Reproduce: `bash run_all.sh`, project in `works/` (`aquakin study check works/studies/<name>`).

## (1) Steady state, kLa 120, WAS 45, 13 C
NH4 0.26, NO3 27.9, TN 30.1 mg N/L; TSS 14.3; COD 42.7; DO 4.3; MLSS 3510 mg/L; SRT 20.5 d; alkalinity 74 mg/L CaCO3.

## (2) Sweep, steady, 13 C: NH4 / TN (mg N/L)
| kLa /d | aeration kWh/d | WAS 30 (SRT 29 d) | WAS 45 (20.5 d) | WAS 70 (13.8 d) |
|---|---|---|---|---|
| 60 | 533 | 0.28 / 21.1 | 0.35 / 22.3 | 0.47 / 23.2 |
| 90 | 800 | 0.21 / 30.0 | 0.27 / 29.0 | 0.38 / 27.8 |
| 120 | 1067 | 0.20 / 31.3 | 0.26 / 30.1 | 0.37 / 28.6 |
| 180 | 1600 | 0.19 / 32.1 | 0.25 / 30.7 | 0.36 / 29.2 |
| *added* 55 | 489 | 0.34 / 15.7 pass | 0.41 / 18.02 (just fails) | 0.54 / 20.3 |
| *added* 50 | 444 | 0.47 / 8.4 pass | **0.55 / 11.7 pass** | 0.69 / 15.5 pass |
| *added* 45 | 400 | 3.11 / 5.6 | 1.03 / 4.4 pass | 1.07 / 8.7 pass |
| *added* 40 | 356 | 20.8 / 23.1 | 14.5 / 16.5 | 5.9 / 7.8 |

If you must stay in the grid: kLa 60, WAS 30 is nearest, TN 19.5 with the daily cycle at 13 C, 21.5 at 8 C: still fails.

## (3), (4) 14 days with the daily cycle, kLa 50, WAS 45, days 7-14
| | 13 C | 8 C | limit |
|---|---|---|---|
| highest ammonia (15-min) | 1.26 | 1.82 | 5 |
| mean ammonia | 0.76 | 1.11 | 2 |
| mean TN | 10.7 | 14.9 | 18 |
Means are flow-weighted. 8 C is a plant already settled at 8 C, not a sudden cooling.

## (5) Frozen study: `permit`
After changing the tank volume 2000 -> 1800 m3: `permit` "fresh, frozen"; the 13 others "stale - the flowsheet has changed". Re-running permit gave the same numbers. The volume is back at 2000 and all are fresh.

## (6) Aeration electricity
444 kWh/d x 365 x 0.13 = **$21,100/yr** (benchmark formula: 8 mg/L x volume x kLa / 1.8 kg O2/kWh). kLa 60 would be $25,300, kLa 120 $50,600.
aquakin's blower calculation (4.5 m depth) gives 216 kWh/d ($10,200) in clean water, or 359 kWh/d ($17,100) with alpha 0.6. I would budget $17-21k.

## Inputs I assumed
Shipped ASM1, default 20 C parameters corrected for temperature. COD/TKN/NH4/alkalinity split by the default municipal fractions. Only the FLOW varies +/-35 %; concentrations are constant.
Ideal clarifier, 99.8 % capture (no blanket or washout check). kLa is the kLa in the mixed liquor; saturation 8 mg/L at all temperatures.

## How sure
- High: the requested grid fails TN; one aerated tank nitrifies fully and leaves the nitrate.
- Moderate: that kLa 50 works. DO is only about 0.45 mg/L there and the margin is narrow: at 40 nitrification is lost, above 55 TN fails. +/-10 % air, +10 % flow, K_OA 0.8 and b_A 0.1 (one at a time, plus b_A at 8 C) all still pass; worst peak 2.55.
- In practice run it on low-DO or ammonia control, not a fixed kLa, or cycle the air. The air is low, so check that the tank stays mixed: the mixing energy is reported as 0 and is not in the cost.
