# Upgrade sizing, pre-denitrification, 14,500 m3/d (Dana)
Script: `python final.py` (uses `plant_lib.py`; output in `final.log`; diurnal check `dyn.py`, sensitivities `sens.py`).

## Recommended
| | |
|---|---|
| Total sludge age | 20 d (aerobic 15 d); must be able to run at 25 d |
| Anoxic / aerobic volume | 5,000 m3 / 15,000 m3 (20,000 m3, HRT 33 h); **aerobic basin in 3 compartments in series** |
| Internal recycle / RAS | 3 Q = 43,500 m3/d / 1 Q = 14,500 m3/d |
| Wastage | 930 m3/d of mixed liquor |

| Average load, steady state | 9 C | 21 C (same volumes and wastage) |
|---|---|---|
| Ammonia, mg N/L (aerobic basin fully mixed) | 0.7 | 0.2 |
| Ammonia with 3 compartments | 0.2 | 0.1 |
| Nitrate, mg N/L | 5.4 | 6.1 |
| Total N, mg N/L (incl. 1.0 for inert soluble organic N) | 8.8 | 9.2 |
| Alkalinity, mg/L as CaCO3 | 102 | 98 |
| MLSS, mg TSS/L | **3,300** (2,550 model + 730 mineral) | 2,800 |
| Wasted sludge, kg TSS/d | **3,050** (2,370 model + 680 mineral) | 2,600 |
| Effluent TSS, mg/L (set, not predicted; ~210 kg/d more solids leave this way) | 16 | 17 |
| Oxygen to aerobic basin, kg O2/d (field, DO 2) | **4,800** | **5,480** |

Oxygen is the actual process requirement at average load. Clean-water (SOTR) about 10,500 at 9 C and 12,500 kg/d at 21 C if alpha = 0.6, beta = 0.95.
Blowers must also cover the peak: +20 % load needs 5,760 kg/d at 9 C, before any hourly peaking.

## Alkalinity
Sufficient on these data: ~100 mg/L left, target >= 50-70. Not lavish: 65 if TKN is 58, 74 at 20 % stronger sewage, 42 if raw alkalinity is
180. It relies on denitrification working (returns ~90 mg/L). Leave space for lime/caustic dosing. The model does not slow nitrification at
low alkalinity, so this is a judgement on the residual, not a model prediction.

## Basis and assumptions
- ASM1, default constants with their temperature factors; influent split with the package's default fractions on total/filtered COD, TKN, NH4, alkalinity.
- **Mineral solids in raw sewage 50 mg/L (assumed; client gave no TSS).** The model has none; I added them by hand. At 80 mg/L MLSS rises ~440 mg/L and sludge ~400 kg/d.
- Inert soluble organic N 1 mg/L (assumed). TSS = 0.75 x particulate COD.
- Effluent solids ~16 mg/L imposed; a 1,000 m2 x 4 m settler with benchmark settling constants gave 16 (19 at +20 % load). Clarifier design still to be done.

## Margin at 9 C and confidence
- 20 % more load: MLSS 3,940, NH4 unchanged. This is why 20,000 rather than 18,000 m3. TN limit is comfortable: 12 in the worst denitrification case.
- Ammonia is the governing risk. ASM1 passes at 9-10 d aerobic (NH4 ~1.3); textbook Metcalf & Eddy nitrifiers agree with ASM1 (0.9 vs 0.7).
  With slow nitrifiers (growth -20 %, decay x3) NH4 is 3.0 mixed, 2.05 in 3 compartments (just fails), 1.2 in 3 compartments at 25 d (MLSS 3,940).
  So the design survives that only with compartments AND 25 d at average load. Slow nitrifiers plus peak month together are not covered.
- Diurnal swing (+/-30 % flow, +/-20 % strength): daily mean NH4 0.72, peak 1.0 (mixed).
- Checks: N and COD balances close; oxygen reproduced by hand (3,795 COD + 4.57 x 438 N - 2.86 x 360 N + 29 DO = 4,796).
- Confidence: oxygen +/-15 %, sludge and MLSS +/-20 %, TN good, ammonia pass likely but depends on nitrifiers. **Before pouring concrete**: measure raw
  TSS/VSS, winter peak-month load, soluble/inert COD, and nitrifier growth rate at 9-10 C. These are the numbers that could move the volume.
