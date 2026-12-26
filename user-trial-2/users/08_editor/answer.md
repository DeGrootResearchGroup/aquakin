# Answer (Sofia)

Steady-state model results, all from the editor. Project: `my_plant.yaml` with `studies/`.

| Case | Ammonia-N (mg/L) | Nitrate-N (mg/L) | TN (mg/L) | Effluent TSS (mg/L) | MLSS, aerobic (mg/L) | Permit (NH3 3, TN 15) |
|---|---|---|---|---|---|---|
| 14 C, waste 80 m3/d  | 0.55 | 5.09 | 7.43 | 12.3 | 3,910 | met |
| **14 C, waste 110 (today)** | **0.80** | **4.90** | **7.38** | **10.8** | **3,090** | **met** |
| 14 C, waste 160 | 1.45 | 4.52 | 7.55 | 9.5 | 2,340 | met |
| 9 C, waste 80  | 1.12 | 4.66 | 7.57 | 12.9 | 4,260 | met |
| 9 C, waste 110 | 2.11 | 4.17 | 7.94 | 11.3 | 3,360 | met, thin margin on ammonia |
| 9 C, waste 160 | 12.96 | 1.17 | 15.69 | 9.7 | 2,510 | **FAILS both** |

At 9 C the ammonia limit is reached just under 125 m3/d (3.05 mg/L at 125; 4.80 at 140).
Advice: waste 110 or less in winter, better 80-100; do not go to 160.

## Inputs and assumptions
- Influent 5,000 m3/d; COD 400, TKN 38, ammonia 26, alkalinity 250 mg/L as CaCO3, 14 C. Split into the model's fractions by the package defaults, not measured.
- One "Activated sludge tank" with zones anoxic 600 m3 and aerobic 1,800 m3 (DO 2.0), internal recycle 15,000 m3/d.
- RAS 5,000 m3/d constant; waste = clarifier underflow - RAS, taken from the underflow. Underflow 5,080 / 5,110 / 5,160.
- MY GUESS: clarifier 500 m2, 4 m deep (not on my sheet). With 350 m2 at 9 C and 110 m3/d: ammonia 2.21, TN 8.24, TSS 13.8.
- Model asm1, its own default values, not calibrated to my plant. Winter = influent1.T_offset -5 (effluent shows 9.00 C). Same influent strength in winter.

## How sure
- Arithmetic: good. Solids balance over the clarifier closes; saved, closed, reopened, same numbers.
- Trends: good (short sludge age plus cold loses nitrification).
- Absolute values: moderate for N, low for TSS. Steady averages with DO always 2; daily peaks will be higher, so 2.1 against 3 in winter is not comfortable. Compare with plant data before promising anything.

## Evidence
- Table for Excel: `studies/waste_and_winter/results/comparison.csv` (no units in the file)
- Picture: `manager_ammonia_vs_waste.png` (screen snip). Orange = 9 C, blue = 14 C; horizontal axis 5,080-5,160 means waste 80-160 m3/d; "limit" = ammonia 3 mg/L.
- Screens: `shots/36_base_results.png`, `shots/49_winter.png`, `shots/50_scrolled.png`, `shots/52_reopened.png`, `shots/57_chart.png`; the wrong winter run is `shots/47_scres.png`.
- No final.py: editor only. To redo: `aquakin-ui my_plant.yaml`, Studies tab, Run.
