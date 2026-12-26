# A2O phosphorus options (20,000 m3/d, 18 C, steady state)

`final.py` (main table) and `final.py --sens` (sensitivity); outputs in `final.out`, `sens.out`. Run after `source /opt/trial/activate`. aquakin 0.6.0, model `asm2d`.

| | (a) none | (b) FeCl3 40 % to aerobic | (c) acetic 80 % to anaerobic |
|---|---|---|---|
| Product, L/d | 0 | **3,000** | **1,150** |
| Active dose | - | **587 kg Fe/d** (29 mg Fe/L) | **1,049 kg COD/d** (52 mg COD/L; 984 kg acetic acid/d) |
| TP, mg/L (limit 1.0) | **4.69 fails** | 0.80 | 0.79 |
| ortho-P, mg/L | 4.43 | 0.20 | 0.10 |
| TN, mg/L (12) | 8.8 | 9.3 | 7.8 |
| Ammonia-N, mg/L (3) | 0.66 | 1.9 | 0.76 |
| TSS, mg/L (25) | 11.7 | 14.6 | 13.0 |
| Effluent alkalinity, mg/L CaCO3 | 104 | 43 | 113 |
| Waste sludge, kg TSS/d | 1,650 | 2,810 | 2,178 |
| Extra sludge, kg TSS/d | 0 | **+1,160** | **+528** |
| Product cost, $/yr | 0 | 383,000 | 399,000 |
| Sludge disposal, $/yr | 271,000 | 462,000 | 358,000 |
| **Total, $/yr** | 271,000 | **845,000** | **756,000** |
| Above (a), $/yr | - | 574,000 | 485,000 |

Energy excluded (acetic needs about 500 kWh/d more air than ferric, about $20,000/yr at 0.12 $/kWh).

## Recommendation: (b) ferric chloride
Option (a) cannot comply. With default constants acetic is about 10 % cheaper, but that lead is smaller than the model uncertainty:

| Constant changed | Dose for TP 0.8 | Total $/yr |
|---|---|---|
| Ferric, precipitation rate x2 | 2,360 L/d (461 kg Fe/d) | 724,000 |
| Acetic, PAO decay +20 % | about 1,500 L/d (TP 0.76) | 888,000 |
| Acetic, PHA uptake -25 % | about 1,560 L/d (TP 0.78) | 911,000 |

Acetic also fails steeply: 1,180 L/d gives TP 1.31 if PAO decay is 20 % higher. Ferric falls off gently (1,800 L/d gives about 1.04). Ferric does not depend on keeping a PAO population. Install 3,000 L/d or more of capacity, expect to run lower, jar-test, and trim on ortho-P. Do not overdose: 3,500 L/d gives NH4 2.8 (alkalinity 36).

## Inputs and assumptions
- Product: 0.40 x 1.42 x 55.845/162.2 = 0.1956 kg Fe/L; 0.80 x 1.07 x 64/60.05 = 0.912 kg COD/L.
- Target TP 0.80 (20 % margin on the monthly mean).
- RAS 20,000, internal recycle 60,000, waste 350 m3/d (SRT 15-16 d, MLSS 2.4-4.1 g/L). DO 2 mg/L. Clarifier 1,500 m2 x 4 m is my assumption and controls TSS and particulate P.
- Feed split (mine), COD: SF 75, VFA 20, SI 25, XI 40, XS 110, XH 10. NH4 29.6 and PO4 4.05 rather than 28 and 4.8, so that TKN 38 and TP 6.5 hold with the model's N and P contents. Model feed TSS is 121.5, not 110.
- I added the acidity of both products (3 eq/mol Fe, 1 eq/mol acetic). The package's own ferric dose omits it (NH4 would read 0.7 instead of 1.9).

## How sure
- Good: kg conversions; mass balances (P 130 kg/d in and out; Fe closes to 0.1 kg/d); that (a) fails.
- Moderate: doses, about +/-30 % for either. The model is not calibrated to this plant, and its docs cite no comparison with measurements. The ferric dose is about 3.9 mol Fe per mol P removed, higher than the 2-3 I would expect, so probably conservative.
- Weak: the cost ranking of (b) and (c), a near tie. TSS depends on default settling.
- Winter: at 14 C both miss ammonia (4.4-4.5 mg/L) at this wastage. Needs a longer SRT, not checked.
- Steady state only: no diurnal or wet-weather peaks.
