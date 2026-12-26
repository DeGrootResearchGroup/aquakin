# Ozone contactor: residual, CT, bromate

Run `python final.py` (model: `my_water.yaml`; sensitivity checks: `checks.py`; outputs: `out.txt`, `checks.txt`).

## Result, pH 7.9, 12 C, 5 tanks in series, 14 min
| Transferred dose mg/L | O3 out mg/L | CT exposure mg min/L | CT (residual x T10) mg min/L | BrO3- ug/L, model | plausible range |
|---|---|---|---|---|---|
| 1.0 | 0.22 | 4.8 | 1.5 | **13** | 3-18 |
| 1.5 | 0.41 | 8.9 | 2.8 | **31** | 8-42 |
| 2.0 | 0.61 | 13.0 | 4.1 | **49** | 12-64 |
| 2.5 | 0.80 | 17.1 | 5.5 | **66** | 16-84 |

CT exposure = sum over the tanks of C x 2.8 min. The conservative CT = outlet residual x T10, T10 = 0.487 x 14 = 6.8 min (5 tanks). Both start after the 0.4 mg/L demand.

**No dose gives a safe margin under 10 ug/L at pH 7.9.** The model crosses 10 ug/L at 0.91 mg/L dose and 5 ug/L at 0.74. 1.0 mg/L is borderline; 1.5 and above should be expected to fail unless a bench test shows otherwise.

## pH 6.8 at 2.0 mg/L (was 49 ug/L)
- Same half-life and Rct: **31 ug/L** (-37 %), residual 0.61, CT 13.0.
- If acid also slows the decay (18 min) and lowers Rct (0.8e-8), my assumption: **19 ug/L** (-62 %), residual 0.97, CT 16.7.
So roughly 40-60 % less bromate, still over 10. Half-life and Rct must be measured at pH 6.8. Max dose for 10 ug/L: 1.14 to 1.42 mg/L.

## Ideal plug flow (pH 7.9)
| Dose | O3 out | CT exposure | CT (residual x T10 = 14 min) | BrO3- |
|---|---|---|---|---|
| 1.0 | 0.20 | 5.1 | 2.8 | 13 |
| 1.5 | 0.37 | 9.4 | 5.2 | 33 |
| 2.0 | 0.55 | 13.7 | 7.7 | 54 |
| 2.5 | 0.73 | 18.0 | 10.2 | 74 |

Residual about 10 % lower, exposure 5 % higher, bromate 2-11 % higher; creditable CT nearly doubles, so plug flow lets you use a lower dose for the same CT.

## Inputs and assumptions
- Inlet ozone = dose - 0.4. Half-life 9 min and Rct 2e-8 taken as measured at 12 C, constant along the contactor. The shipped OH--only decay is replaced; k_O3 and k_make are tuned so a simulated bench batch reproduces both.
- Br- 1.377 uM; C_T 2.86 mM from alkalinity (acid in a closed system keeps C_T).
- Ozone-bromine constants scaled 20 to 12 C with 37 kJ/mol (x0.65), pKa(HOBr) 8.9: my judgement. Unscaled: 19/42/63/81 ug/L.
- Carbonate radical lost to DOC at 40 L/mgC/s (76 /s): my judgement. 30 to 200 /s gives 64 to 42 at 2.0 mg/L; with no such sink 144, which I reject.

## How sure
- Residual and CT: good (about +-10 %, given the bench data); residual agrees with 1.6/(1+k tau/5)^5.
- Bromate: weak in absolute terms. The documentation says the model is not to be relied on in low-bromide water (1.4 to 4 times the measured value at 0.22 mg/L). The lower end of the range is the model / 4; the upper is the slow radical sink.
- It could also be low: OH made during the initial demand is left out and could add about 4 ug/L. Halving Rct to 1e-8 gives 7/18/30/42.
- The dose, pH and plug-flow trends are sturdier than the levels. Confirm with a bench bromate test at 1.0 and 1.5 mg/L, both pH values, before deciding.
