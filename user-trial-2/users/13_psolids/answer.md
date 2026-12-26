# Bio-P plant, 12,000 m3/d, 16 C: with and without 90 mg/L inorganic solids

Run: `source /opt/trial/activate; python final.py` (needs `plantlib.py`; about 1 min). Sensitivities: `sens.py`. ASM2d, steady state.

| | no clay | with clay | with clay, pump as "no clay" |
|---|---|---|---|
| Wastage, m3/d (sludge age 12.0 d; last column 12.7 d) | 357 | 377 | 357 |
| MLSS (aerobic tank), mg/L | 2,630 | **3,960** | 4,140 |
| of it influent clay, mg/L | 0 | **1,400** | 1,475 |
| Sludge wasted, kg TSS/d | 1,820 | **2,890** (clay 1,021) | 2,860 |
| Effluent TSS, mg/L | 12.0 | **14.2** (clay 5.0) | 14.6 |
| Effluent TP, mg P/L | 0.61 | **0.51** | 0.52 |
| Effluent ortho-P, mg P/L | 0.18 | **0.18** | 0.18 |
| Effluent ammonia, mg N/L | 2.2 | **2.3** | 2.2 |
| Clarifier solids loading, kg/m2/d | 70 | **106** | 110 |

"Clay" is only the influent inorganic solids. Stored polyphosphate salts add about 150 mg/L more mineral matter to the MLSS in either case.

**Clay balance (with clay, SRT 12 d):** in 12,000 x 90 = 1,080.0 kg/d; out 58.6 (effluent) + 1,021.4 (waste) = 1,080.0 kg/d.
P: 72.0 in = 5.9 + 66.1 out. The package balance of COD, N, P closes too. Hand check: 1,080 kg/d x 10.35 d / 8,000 m3 = 1,400 mg/L.
**TSS check:** XTSS equals the sum of organic parts, polyP and clay in the effluent, waste, clarifier feed and underflow to 2e-7; `evaluate` gives the same figures.

## Limits
- Effluent TSS 14.2 against 20: **met**, if the sludge settles as the default settler assumes.
- MLSS 3,960 against 4,500: **met by about 12 %**, but only with the 12 d counted on all sludge, clarifier included.
  Counted on the tanks alone this plant is at 10.4 d; at 12.1 d on tanks the MLSS is about 4,515: **just over the limit**.
- Without clay the model would say 2,630 and show a comfortable plant. That is wrong for us.

## Assumptions
- Feed: SA 30, SI 20, SF 100, XI 60, XS 210 (COD); no biomass in the feed; TSS 202.5 (0.75 g/g COD) + 90 = 292.5.
- Default N and P contents would give TKN 39.8 and TP 8.0, so I lowered those of XS and SF (x0.667 N, x0.355 P) to hit 36 and 6.
- One mixed tank per zone, DO 2.0 in the aerobic, RAS 12,000, internal recycle 30,000 m3/d, waste from the underflow.
- Settler: 900 m2 x 4 m, 10 layers, package-default (BSM1) settling constants.
- Clay is carried in ASM2d's metal hydroxide state with its chemistry off (kPRE = kRED = 0) and in XTSS. A second way (settler told to read XTSS only) gives the same plant.

## How sure
- Clay, MLSS, sludge production: good (+-10 %), mostly mass balance. ISS of 120 instead of 90 gives MLSS 4,430.
- Effluent TSS: weak. Settling speed -30 % gives 17.8; hindered settling constant +50 % (bulky sludge) gives 48 (limit broken). Measure settling.
  Real clay would also make the sludge settle faster; the model only sees more solids.
- Ammonia: +-1 mg/L, average load only. NH4 and TSS will be higher at peaks.
- Ortho-P 0.18: optimistic; uncalibrated model at constant load. I would not promise under 0.5.
