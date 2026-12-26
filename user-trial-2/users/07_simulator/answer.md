# Answer (Lucia)

Script: `python final.py noiss` (A), `python final.py iss bw` (B), `python final.py` (C). Outputs in `out_*.txt`; sensitivities in `sens.py`.
Days 7 to 35 means t = 7 to 35 d (8 April to 5 May, 28 days). Day 1 = 1 April.

| | **A: signed for effluent and oxygen** (package ASM1, its default settler, no ISS) | **B: signed for MLSS and sludge** (ASM1 + influent ISS, settling constants of my simulator) | C: ISS + package default settler |
|---|---|---|---|
| Effluent NH3-N, mg/L | **0.11** | 0.11 | 0.13 |
| Effluent NO3-N, mg/L | **6.3** | 6.3 | 6.2 |
| Effluent TN, mg/L | **8.7** | 8.4 | 10.1 |
| Effluent COD, mg/L | **53** | 49 | 74 |
| Effluent TSS, mg/L | **18** | 20 | 45 (235 on 13 April) |
| Highest daily NH3-N, all 35 d | **0.14, day 3 (3 April)** | 0.13, day 3 | 0.16, day 3 |
| Highest daily NH3-N, days 8-35 | 0.13, day 17 (17 April) | 0.12, day 13 | 0.15, day 13 |
| MLSS last tank, mg/L | 3,865 (no inorganics from the influent) | **5,390** | 4,710 |
| WAS, lb TSS/d | 3,850 (no inorganics) | **5,380** | 4,680 |
| Oxygen transferred, lb O2/d | **11,640** (7,980 + 3,660; peak 12,300) | 11,690 | 11,420 |

Sludge age 20.7 d (run A, counts the clarifier's solids and the effluent loss).

## Fractions to ASM1 states (every row; mg/L; day 1, COD 487, TKN 43.8)
- SS = Fbs COD = .17 x 487 = 82.8; SI = Fus COD = 29.2; XI = Fup COD = 68.2; XB_H = Fzbh COD = 14.6;
  XS = the remainder, (1-.17-.06-.14-.03) = .60 COD = 292.2. Sum 487.0. XB_A = XP = SO = 0.
- SNH = Fna TKN = 30.66; organic N = 13.14. Particulate organic N = Fnox x 13.14 = 5.91, of which
  .086 x 14.6 + .06 x 68.2 = 5.35 is already inside XB_H and XI, so XND = 0.57. SND = 13.14 - 5.91 = 7.23.
  Sum: 30.66 + 7.23 + 0.57 + 5.35 = 43.8.
- COD and TKN return within 1e-13 on all 35 rows (derived_COD, derived_TKN).
- On 30 April XI + XB_H hold 0.10 mg N/L more than the particulate organic N allows: XND = 0, SND 0.10 lower; TKN still closes.
- SALK = 5.4 mol/m3. ISS = its own inert solid in B and C. TP and pH are not used: ASM1 has neither.

## Other assumptions
- Each daily value held for its day (steps). Start = steady state at the flow-weighted mean load.
- 1 MG = 3785.41 m3. The return flow is 4.2 MGD net to tank 1; clarifier underflow 4.26 MGD, of which 0.06 wasted.
- ASM1 default 20 C rates, corrected by the package to each day's temperature. TSS = 0.75 x particulate COD (+ ISS in B, C).
- DO by a control loop at 2.0 (held). Oxygen = kLa (8 - DO) V: process oxygen, not standard oxygen; no alpha, so no air flow is given.

## How sure
- Balances: COD and N close to 1e-6; oxygen from the COD/N balance agrees within 0.1%.
- NO3, TN, oxygen: good, for this uncalibrated model (perhaps 10 to 15%, my judgement).
- NH3: "well nitrified, a few tenths at most". With my simulator's nitrifier rates it is 0.25 (max day 0.33), not 0.11.
- Effluent TSS, and particulate COD/N: weak, set by uncalibrated settling constants. With ISS, the package's settler loses
  the blanket on 13-14 April and mine does not. Settling test (SVI/ZSV) needed before saying anything about that peak.
- "My simulator's" settling and nitrifier numbers in B and sens.py are from memory, not checked.

## What differs from BioWin
- State names SS, SI, XI, XS, SNH, SND, XND, not Sbsc etc. No Fbs/Fus/Fup/Fna/Fnox entry; the package's own `InfluentFractions` are other
  definitions (f_su is a fraction of FILTERED COD, not total; SND is a fixed g N/g COD of SS).
- N of inert particulates and biomass is inside XI and XB_H and must be taken off XND.
- No influent ISS, so the package's MLSS and WAS are lower than mine by about 1,500 each (mg/L and lb/d). No P, pH, colloidal COD, soluble inert N, or volatile split; "NO3" includes nitrite.
- "Alkalinity" means mg CaCO3/L in `characterize_influent` but mol/m3 in the SALK state.
- No US units: MGD, gal/d, ft3/d are refused; volumes m3, area m2, sludge kg/d, temperature in K (degC if declared, no F).
- Daily data are joined by straight lines, not held as an itinerary does; repeat the times to hold them.
- DO saturation fixed at 8.0 mg/L at any temperature, alpha 1, kLa ceiling 360 1/d (used here: up to 169). kLa instead of air flow.
- Clarifier takes the UNDERFLOW (RAS + WAS), not the RAS; no reaction in it. Settling constants are BSM1's, stiffer than mine.
- TSS = 0.75 x COD, not VSS + ISS. Heterotroph decay 0.62 1/d with regrowth; nitrifier muA 0.8, bA 0.05, KNH 1.0 at 20 C.
- The start is not a seed file: ask for `steady_state()` yourself, or the tanks start at 500 mg/L heterotroph COD.
- SRT counts clarifier solids and effluent loss.
