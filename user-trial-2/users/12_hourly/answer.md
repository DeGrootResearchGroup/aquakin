# Aeration options - ten days, 10/28-11/06/2026 (run `python final.py`; output in final_output.txt)

| | (a) constant air, as now | (b) DO setpoint 1.5 | (c) ammonia-based |
|---|---|---|---|
| Effluent NH3-N, hourly mean, mg/L | 0.50 | 0.62 | 0.97 |
| Effluent NH3-N, hourly peak, mg/L | 0.80 | 1.00 | 1.37 |
| Clock time of peak | 4 pm (10/28 16:00) | 4 pm | 4 pm |
| Worst day's flow-weighted mean, mg/L | 0.55 | 0.69 | 1.05 |
| Hours above 4 mg/L (of 240) | 0 | 0 | 0 |
| Oxygen transferred, lb/d | 7,050 | 6,720 | 6,180 |
| Blower energy, kWh/d | 4,110 | 2,480 (-40 %) | 2,050 (-50 %) |
| Mean air, scfm | 4,900 | 2,950 | 2,450 |
| Basin DO min / mean, mg/L | 3.1 / 4.4 | 1.4 / 1.5 | 0.5 / 0.6 |
| Lowest alkalinity left, mg/L CaCO3 | 35 | 50 | 74 |

The daily peak moves between about 4 and 7 pm; the average day peaks 4-5 pm. In the basin it is 2 pm; the clarifier's 0.67 MG delays it.
With textbook kinetics all three meet the 6 daily max and 3 monthly mean (ten days, not a month).

## How sure
- **Ammonia: not very.** The nitrifiers are textbook and unchecked against our own effluent data. DO-1.5 case:

| Changed | mean | peak | h > 4 |
|---|---|---|---|
| base | 0.6 | 1.0 | 0 |
| growth 0.5 instead of 0.8 /d (20 C) | 1.7 | 2.9 | 0 |
| decay 0.15 instead of 0.05 /d | 1.3 | 2.2 | 0 |
| both | **5.4** | **8.1** | **176** |
| perfect clarifier | 0.4 | 0.6 | 0 |
| COD = 2.4 x cBOD5 | 0.8 | 1.3 | 0 |

  In the "both" case even today's constant air gives mean 3.3, peak 5.5 (88 h > 4), and ABAC capped at DO 2 gives mean 4.5, peak 7.0. If we see under about 1 mg/L now, that case is ruled out.
- **Saving (40-50 %): fairly sure**, if the blowers turn down that far at the same efficiency; 35-44 % for (b) in the cases run. Absolute kWh +/-30 % (alpha, SOTE, blower efficiency assumed). One reading of blower amps fixes it.
- **Oxygen: +/-10 %**; my sum agrees within 0.5 % with a separate COD + nitrogen balance.
- **Alkalinity**: ASM1 does not slow nitrification when alkalinity runs out. 35 mg/L left with constant air is marginal for pH; real ammonia could be higher than shown there. Less air helps (some denitrification).
- **Clarifier**: at these flows and 22,000 gal/d waste the model (standard benchmark settling) puts the blanket at the weir: MLSS ~3,700, effluent TSS ~55 mg/L mean, 180 at peak. I do not believe our effluent looks like that; settling is unmeasured. The perfect-clarifier runs bracket it.

## Recommendation
1. First take effluent/basin NH3 grabs at 2-7 pm for a week with alkalinity, blanket depth and MLSS, and fit nitrifier growth to them.
2. If afternoon ammonia is under ~1.5 mg/L now, go to **DO 1.5 mg/L**: about 1,600 kWh/d saved with little permit risk. That is most of the prize.
3. Then add ammonia trim on top, DO limits about 1.0 to 3.0, with full air above ~3 mg/L NH3. Do not run the 0.5 DO simulated in (c) as the routine floor: only ~400 kWh/d more, with bulking risk on a clarifier that may be tight. ABAC's real value is the upper override.

## Inputs and assumptions
- Units: gpm x 1440 x 0.003785412 = m3/d (mean 1,948 gpm = 2.806 MGD = 10,621 m3/d); 0.9 MG = 3,407 m3; 6,400 ft2 = 594.6 m2; 14 ft = 4.27 m; RAS 5,300, WAS 83.3 m3/d; K = (F-32)/1.8+273.15; lb = 0.4536 kg.
- COD = 2.03 x cBOD5: the ratio at which the package's raw-sewage BOD (0.65 x biodegradable COD) returns our cBOD5, with its default fractions. Resulting TSS 232 vs 205 measured. TKN = 1.45 x NH3; alkalinity 230.
- 10/30 05:00 and 06:00 are missing: filled with the other days' average at those hours. Clocks went back 11/01; the file shows 24 ordinary hours and an unshifted pattern, so stamps used as printed. Hourly values taken as readings at the stamp.
- Start-up: steady state on the mean feed, then the ten days once as warm-up. Three times changes nothing.
- ASM1, default 20 C constants, corrected to wastewater temperature. Layered clarifier with its liquid volume on.
- Air: alpha 0.5, beta 0.95, saturation 9.09 at 20 C, 14 ft submergence (assumed), SOTE 6 %/m x 0.9 fouling, 10 kPa losses, 60 % wire-to-air. "As now" kLa 415 /d (clean water), chosen so DO never drops below 3. Same maximum for (b) and (c); minimum 80 /d for mixing.
- (c): DO target = 1.0 + (NH3 - 1.5), limited to 0.5-2.0; ideal probes.
