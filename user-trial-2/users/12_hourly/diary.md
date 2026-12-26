# Diary - Marcus

## 1. Look at the file (pandas)
238 rows, not 240: 10/30 05:00 and 06:00 are missing. The record crosses the US clock change (Sun 1 Nov 2026, 2 am); the file
shows one 01:00 row that day and no repeated hour. Decided to treat the stamps as an ordinary 24 h clock (discussed later).
Flow 980-2627 gpm, mean 1953 gpm = 2.81 MGD.

## 2. Docs read: index, Influents, Control loops, Building a flowsheet, Judging a plant, aeration design in Plant-wide simulation
[GOOD] "Judging a plant" is nearly my flowsheet (one tank, clarifier, RAS/WAS splitter, permit Limits). "Control laws" has an NH4->kLa example.
[MISSING DOC] No page takes cBOD5. Searched for BOD/gpm/MGD/kWh/blower/timestamp: only COD/TKN lab inputs; no US-units recipe and nothing on date/time stamps or gaps in a SCADA record.
[ANNOYING] The influent page says a SCADA export "is read as it stands", but its example has hours 0,6,12. Will try mine as it stands.

## 3. Try to load the SCADA file as it stands with read_influent_csv(column_map=...)
[STUCK briefly] `ValueError Influent row '10/28/2026 00:00,...' has a non-numeric field in column 'Timestamp'`. Clear, but no date stamps accepted and no hint how to convert; did it in pandas.
[ANNOYING] units={'Q':'gpm'} / 'gal/min' / 'MGD' / 'ft3/min' all refused: `Use e.g. 'd','m3/d','K'...`. No US units at all.
[MISLEADING] m.influent(..., T=60., units={"Q":..,"T":"degF"}) -> `the influent's T, without units={'T': 'degC'}, is in kelvin, but 60.0 reads as Celsius; pass 333.15 for 60 °C.` I had SAID degF. Following the advice would run the plant at 140 F. (I know 60 F = 15.6 C = 288.7 K.)
[ANNOYING] print(model) dumps pages of raw arrays and ASTs; model.summary() is what the docs say.

## 4. cBOD5 -> COD
[MISSING DOC] nothing on turning influent cBOD5 into COD. Found derived_BOD(factor=0.65 for raw sewage) in the API: plan is to invert it - pick COD so the characterized feed gives back my cBOD5.
Noted from the TakacsClarifier reference (not from the user guide): soluble_holdup=False by default, i.e. ammonia skips the clarifier's liquid volume. My clarifier holds 0.67 MG (~4 h), which matters for the peak and its clock time, so I will turn it on. Also: ASM1 has no alkalinity limit on nitrification ("Alkalinity does not limit nitrification" only appears in an aside for asm2d_tud), so watch SALK by hand.

## 5. Influent characterization
Inverted COD:cBOD5 = 2.03 (believable; textbook 2.0-2.2). Cross-checks that pass: mean flow 1948 gpm = 2.806 MGD = 10,621 m3/d; model TSS 232 vs 205 measured (13% high); TKN closes at 39.1. [GOOD] derived_TSS/TKN/BOD make that check easy.

## 6. Steady state on the mean feed (steady_state(), evaluate())
[GOOD] built first time from the "activated-sludge line" page, converged in seconds.
IdealClarifier: MLSS 5,155. TakacsClarifier with my real area/depth: MLSS 3,735, effluent TSS 61 mg/L, 15 t of sludge parked in the clarifier.
[SILENT] That is a clarifier with its blanket at the weir, yet steady_state/evaluate/check say nothing: "Plant check: OK", no note. 
[MISLEADING] evaluate().sludge['SRT']=18.0 d counts clarifier solids, and 'production' 910 kg/d is only the WAS (647 kg/d more goes over the weir). The aeration-basin SRT an operator uses is 3735*3407/(910+647)= 8.2 d. The fine print is in SludgeMetrics.notes, not in the evaluate output.
Raw-sewage alkalinity: basin SALK falls to 1.0 meq/L (50 mg/L CaCO3) on average.

## 7. First hourly runs (steady state -> 10-day record once as start-up -> record scored)
[GOOD] forward_fast=True: 20 days of the plant in ~16-45 s. Ammonia stays below 1 mg/L at DO>=3; 0 h over 4.
[SILENT] Takacs effluent TSS swings 15-180 mg/L daily (blanket over the weir every afternoon); no warning from the package.
[SILENT] ASM1 will nitrify through the alkalinity: SALK falls to 0.7 meq/L (35 mg/L CaCO3). Never flagged; I only saw it because I printed it.
Picking the "as now" kLa by the DO: need min DO about 3 => kLa(clean) ~ 410 /d (between 350 -> 2.1 and 450 -> 3.5).
Note PI default kla_max is 360/d, below my existing blowers: set kla_max explicitly to the present blower output.

## 8. Scoring (s4.py): constant air at kLa 415/d -> DO 3.1-5.9
[GOOD] plant.mass_balance closes to 1e-5. My own oxygen-transfer sum (7,051 lb/d) agrees with COD burned + 4.57 x N nitrified - 2.86 x N denitrified from it (3,189 vs 3,198 kg/d).
[MISSING DOC] No report gives "oxygen transferred, lb/d": wrote kLa*(sat-DO)*V myself (alpha, theta, beta by hand). evaluate gives blower kWh and air flow. Mass-balance 'gas' COD (2,033 kg/d) is NOT the oxygen: it is net of nitrate; would have been 36% low had I used it.
[MISLEADING?] Limit(6, basis="max", period=1.) returned 0.553 while my hourly peak is 0.80. Checking the reference.
[ANNOYING] forgot what the auto DO loop's signal is called; docs do not state it. Listing signals_at.

## 9. Three strategies run (constant 415/d; DO 1.5; ABAC cascade NH4 -> DO target 0.5-2.0 -> PI -> kLa)
[GOOD] The cascade: no "NH4 trims DO setpoint" recipe in the docs, but ExpressionController publishing "[SO] - target" and a PIController with measured_signal and setpoint 0 worked first time.
[MISLEADING] auto DO loop signal is '_aer_basin_kla' (only found by printing signals_at).
Limit(basis="max", period=1) = worst flow-weighted DAY; without period = highest instant. Documented; for a US "daily maximum" on a 24-h composite period=1 is right, on a grab it is not. The page says "a daily maximum" but its example uses no period. I report both.

## 10. Sensitivity runs (s5.py; muA 0.8->0.5 /d, bA 0.05->0.15 /d, ideal clarifier, COD ratio 2.4, no clarifier hold-up, longer start-up)
Process note: I briefly had two solves running at once (both went to background past 2 min); killed my own two and reran one at a time with logs in this folder.
Big finding: with slower nitrifiers (muA 0.5 at 20 C AND bA 0.15, both inside the model's own bounds) constant air already gives mean 3.4, peak 5.5. So the "ammonia < 1" answer rests on textbook kinetics I have not checked against our own effluent.
[GOOD] load_model(parameter_set="bsm") prints source, temperature and "a starting point for calibration" - honest.
[MISSING DOC] nothing I met says how uncertain an ASM1 default ammonia prediction is on an uncalibrated plant, except vv_asm1's "the ammonium over time misses".

## 11. Sensitivity results and wrap-up
Ammonia for DO 1.5: 0.6 mean (base) to 5.4 (slow growth + high decay). Start-up length no effect. Clarifier hold-up off: peak 2 pm instead of 4 pm, 1.08 vs 1.00.
[SILENT] So the package default (soluble_holdup=False) moves the clock time of the peak by 2 h; no page of the guide says so, only the class reference.
Doubted: the base ammonia (textbook kinetics), effluent TSS (default settling). Trusted: oxygen, the relative energy saving.
[GOOD] final.py ran clean; one table for three strategies.

## 12. Re-check of the degF message, T unit alone
influent: the influent's T, without units={'T': 'degC'}, is in kelvin, but 60.0 reads as Celsius; pass 333.15 for 60 °C.
csv: the influent's T, without units={'T': 'degC'}, is in kelvin, but 60.0 reads as Celsius; pass 333.15 for 60 °C.
