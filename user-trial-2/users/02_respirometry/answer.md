# Acetate respirometry: what this test says

**ASM1, 20 C.** Scripts: `final.py` (fits, intervals, `fit.png`), `design.py` (next test), `s5.py` (sensitivity checks).

## Values

| | Estimate | sd | 95 % range | From this test alone? |
|---|---|---|---|---|
| muH, 1/d | 4.3 | 1.2 | 2.3-7.0 | Weakly: only through the slight rise from growth; assumes bH = 0.62 1/d |
| KS, mg COD/L | 21 | 8 | 10-42 | No: only (1-Y)KS = 6.8 +- 1.2 |
| Y_H, gCOD/gCOD | 0.67 | 0.07 | 0.51-0.78 | No: comes entirely from XB_H = 310 |

Medians, with XB_H0 = 310 +- 15 % (the 15 % is my assumption) and the spike NOT assumed.
Correlations: muH-KS 0.94, muH-Y 0.85, KS-Y 0.89. They are not three separate results.

**Determined whatever I assume:** (1-Y)S0 = 39.4 +- 0.3 mg O2/L (total exogenous oxygen, tail included), and KS/S0 = 0.17 +- 0.03.

## My 60 mg COD/L is probably wrong
39.4 mg O2/L from 60 mg COD/L forces Y_H = 0.34, about half of normal. Holding S0 = 60 and XB_H = 310 gives
muH 1.13 +- 0.02, KS 6.6 +- 0.4, Y_H 0.352 +- 0.004: tiny errors, but chi2 is 35.4 against 23.7 when S0 is free
(41 points), about 3.4 sigma worse. The free fit wants S0 = 119 (79-178) mg COD/L. **Do not quote the S0 = 60 set.**
Check the dose arithmetic (1 g sodium acetate anhydrous = 0.78 g COD, trihydrate 0.47), and for other COD in the flask.
The test cannot say why the numbers disagree; a wrong OUR scale or baseline would also do it.

## Why
With DO held, OUR depends only on muH, (1-Y)S0, (1-Y)KS and (1-Y)XB_H/Y (and bH). Five unknowns, four combinations:
`identifiability` finds the exact null direction. One of S0 or XB_H must be measured independently.

## Inputs and assumptions
- DO held at 7 (kLa 1e5 /d); no nitrifiers; no hydrolysis (kh = 0, since the baseline was subtracted); bH = 0.62 1/d; noise 0.6 mg/L/h (chi2 suggests about 0.5).
- With Y = 0.67: bH = 0.3 gives muH 4.1; hydrolysis with a constant baseline subtracted gives muH 3.6 +- 1.3, KS 16 +- 5. Within the errors.
- ASM1 has no storage; washed sludge given acetate often stores it. That would bias Y and muH and is not in my errors.

## Next test
**Weigh the spike.** 240 mg COD/L (known to 2 %) in the same sludge, OUR every 3 min for 5 h. Then, if possible, a separate 20 mg COD/L spike, every 2 min for 80 min.

| Expected sd (with this test) | muH | KS | Y_H |
|---|---|---|---|
| Now | 1.2 | 7.5 | 0.066 |
| If I can recover this test's dose to 3 % | 0.6 | 2.3 | 0.010 |
| + 20 mg COD/L | 0.35 | 1.0 | 0.009 |
| + 240 mg COD/L | 0.13 | 0.8 | 0.007 |
| + both | 0.11 | 0.65 | 0.007 |

- When to sample: the first 60 min alone is not enough (KS 6, Y 0.05). Keep the whole rise (0-120 min) and the decline (about 150-210 min), and go on until OUR is back at the baseline; stopping at 120 min, as I did, cuts off the tail.
- Measure the endogenous rate before and after, take filtered COD at the start and the end (checks S0 and storage), and keep ammonium ample.
- The design assumes muH 4.4, KS 21, Y 0.67 and my XB_H; these are best-case errors.

## How sure
Sure of the lumped values, that one test cannot give all three, and that S0 = 60 conflicts with the rest. Moderately sure of
muH (profile likelihood 2.4-7.1 agrees with MCMC). Y_H = 0.67 is only as good as XB_H = 310.
