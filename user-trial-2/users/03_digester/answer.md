# Digester: 125 -> 165 m3/d from 1 March

Nm3 = 0 C, 1 atm, dry gas. VFA as acetic acid. HRT goes from 20.0 to 15.2 days.

| settled values | today, 125 m3/d, 35 C | 165 m3/d, 35 C | 165 m3/d, 31 C |
|---|---|---|---|
| biogas, Nm3/d | 1800 | **2235** (range 2180-2290) | **2140** (1920-2170) |
| methane, Nm3/d | 1115 | **1380** (1345-1415) | **1330** (1180-1345) |
| extra biogas | - | **+430** (+375 to +490; ceiling +550) | **+340** (+120 to +370) |
| extra methane | - | **+265** (+230 to +300; ceiling +340) | **+215** (+70 to +230) |
| VFA, mg/L | 195 | **250** (240-300) | **290-385** (worst case 810, peak 930) |
| pH | 7.16 | **7.13** | **7.06** (worst 6.96) |
| alkalinity, mg CaCO3/L | 3900 | 3690 | 3560 (worst 3220) |

- **How much:** 32 % more sludge gives about 24 % more gas (21-27 %), because the sludge stays 5 days less.
- **How soon:** about half the gain in 3 days (3-5), 90 % in 8-12 days, all by about 3 weeks (from 1 March: mostly there by 10-14 March).
- **Acids/pH at 35 C:** not a problem. VFA peaks near 260-320 mg/L about 7-10 days in; VFA/alkalinity stays about 0.07-0.08.
- **31 C as well:** costs about 90 Nm3/d biogas and 55 Nm3/d methane against 165 m3/d at 35 C (methane loss could be 35-165), and thins the margin. Acids probably 300-400, worst case 800-900 mg/L with pH just under 7. The model does not sour at 165 m3/d in any case tried; on the slow-methanogen set at 31 C, 200 m3/d still runs (VFA 640) and 250 m3/d (HRT 10 d) sours completely.
- **Advice:** accept the sludge at 35 C, preferably stepping the feed up over 2-3 weeks. Avoid 31 C with the higher feed; if unavoidable, check VFA twice a week and hold the feed if VFA passes 500 mg/L or VFA/alkalinity 0.15.

## Model against lab (16 weeks; means)
| | lab mean (sd) | model | |
|---|---|---|---|
| biogas Nm3/d | 1790 (96) | 1790 | fitted |
| CH4 % | 61.8 (0.6) | 61.8 | fitted |
| VFA mg/L | 194 (16) | 194 | fitted |
| alkalinity | 3903 (127) | 3903 | fitted |
| ammonia N | 1022 (42) | 1022 | fitted |
| pH | 7.15 (0.06) | 7.16 | **not fitted** |

Five unknowns were fitted to five means, so that match proves little; pH is the only independent check of the level. Week by week (hind.py, own feed and VS each week): biogas error 75 Nm3/d rms, r = 0.61; the other columns are scatter the model does not follow.

## Set-up and assumptions
- ADM1 (aquakin `adm1`), 2500 m3 liquid, 250 m3 headspace (set as `adm1.V_gas`; the default is 300). Base flow 125 m3/d; fit at the lab mean, 123.9.
- Fitted (hydrolysis 0.25 1/d): 77 % of VS degradable (36 % carbohydrate, 31 % protein, 11 % lipid); net cations 5.9 mmol/L; acetate half-saturation 0.46 kg COD/m3 (shipped 0.15, which gave VFA 76 mg/L). The "slow-methanogen" set instead cuts the maximum acetate uptake from 8 to 4.15 1/d; it fits as well and gives the higher VFA figures.
- Assumed, not measured: hydrolysis 0.25 1/d (0.15 and 0.5 in the range; "ceiling" = 10, the shipped value); COD per VS 1.19/1.53/2.87/1.5 for carbohydrate/protein/lipid/inert; feed ammonia 170 mg N/L; neighbour's sludge identical to ours; meter reads dry Nm3.
- **Temperature is my addition**: the package's kinetics do not change with temperature. I slowed hydrolysis by 1.035 per C and organism rates by 1.07 per C. Ranges use 1.024/1.05 to 1.07/1.10, the worst case also 1.85x acetate half-saturation. The lab sheet (34.5-35.4 C) cannot test this.

## How sure
- Gas at 35 C: fairly sure (+/-15 % on the extra). The main unknown is hydrolysis speed, which the lab sheet cannot show: all four values fit equally well.
- VFA and pH at 35 C: sure they stay safe, less sure of the exact figure; the package's own validation missed VFA at short retention times.
- 31 C: direction sure, size a judgement.
- Would help most: digestate TS/VS, feed COD and ammonia, and a batch gas test of both sludges.

Scripts: `final.py` (needs `fit.json`, made by `fit.py`; uses `model.py`, `fit_build.py`, `scen.py`), ranges in `s2.py`, weekly comparison in `hind.py`. Output saved in `final_out.txt`.
