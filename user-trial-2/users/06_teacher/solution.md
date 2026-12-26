# Solution: why nitrifiers wash out

Numbers come from `python final.py` (about 1 minute); the students' `exercise.py` takes about 35 s the first time on a 4-core machine.

**Plant.** One tank of 500 m³ (12 h), 1,000 m³/d, oxygen held at 2 mg/L, return sludge 1,000 m³/d, ideal settler (loses no solids, holds no sludge), wastage straight
from the tank. So sludge age = 500 m³ / wastage flow, exactly. Model ASM1. Sewage: 40 mg N/L ammonia, 280 mg/L COD, 7 mg/L biodegradable organic N, no nitrifiers.

**"Nitrification holds"** means: steady effluent ammonia is at most 10 mg N/L (the same limit as in part 4). Another limit gives another minimum sludge age; see below.

## Expected table

| Temperature | muA (1/d) | bA (1/d) | Minimum sludge age, simulation | By hand, S = 10 mg/L | Days until ammonia passes 10 mg/L: wastage doubled, 8 d to 4 d |
|---|---|---|---|---|---|
| 10 °C | 0.288 | 0.0180 | **5.00 d** | **5.00 d** | **10.1 days** |
| 15 °C | 0.480 | 0.0300 | **3.00 d** | **3.00 d** | never (settles at 2.3 mg/L) |
| 20 °C | 0.800 | 0.0500 | **1.80 d** | **1.80 d** | never (settles at 0.8 mg/L) |

At 15 and 20 °C a sludge age of 4 d is still above the minimum. To make all three fail, start each at 1.6 times its own minimum:

| Temperature | Sludge age before, after | Days until ammonia passes 10 mg/L |
|---|---|---|
| 10 °C | 8.0, 4.0 d | 10.1 |
| 15 °C | 4.8, 2.4 d | 6.1 |
| 20 °C | 2.88, 1.44 d | 3.8 |

From 6 d to 3 d at 10 °C it takes only 3.2 days: less reserve, faster loss.

![Steady ammonia against sludge age, and ammonia after the wastage is doubled](solution.png)

## The formula to fill in

```python
f = theta ** (celsius - 20)
return 1 / (muA * f * S / (K_NH + S) * O / (K_OA + O) - bA * f)
```

By hand at 10 °C: f = 1.10757^-10 = 0.360; 0.288 x 10/11 x 2/2.4 - 0.018 = 0.200 per day; SRTmin = 5.0 d.

## Why simulation and formula agree, and when they do not

They agree to 0.002 d because the formula *is* the nitrifier balance of the simulated tank: at steady state, growth = decay + wastage. The simulation adds nothing to that
balance as long as you put in the S, O, temperature and sludge age the nitrifiers really have. What it adds is S itself (the formula cannot tell you the ammonia after a
washout), and time. A student whose hand value differs has usually done one of these (minimum in days):

| What was done | 10 °C | 15 °C | 20 °C |
|---|---|---|---|
| Correct, S = 10 | 5.00 | 3.00 | 1.80 |
| S = 40, the sewage's ammonia | 4.63 | 2.78 | 1.67 |
| Forgot to correct muA and bA for temperature | 1.80 | 1.80 | 1.80 |
| Forgot decay | 4.58 | 2.75 | 1.65 |
| Oxygen 1 instead of 2 mg/L | 5.92 | 3.55 | 2.13 |
| Limit of 2 mg/L instead of 10 | 7.04 | 4.23 | 2.54 |

- **S = 40 is not wrong, it answers another question**: the age below which *no* nitrifiers survive. The tank is completely mixed, so nitrifiers live in the effluent ammonia,
  not in the sewage's. The simulated washout (nitrate gone) is at 4.64, 2.78 and 1.67 d. The ammonia there is 36 to 37 mg/L, not 40, because heterotrophs build some
  nitrogen into sludge; the formula with 37 instead of 40 changes by less than 0.01 d.
- Between washout (4.64 d) and 5.00 d at 10 °C the ammonia goes from 37 to 10 mg/L. That cliff is why designers use a safety factor: at 8 d it is 1.5 mg/L.
- **A real settler loses solids.** If 0.2 % of the solids slip through (`capture_efficiency=0.998`), 500 m³ / wastage flow overstates the sludge age: at 100 m³/d it says 5.00 d,
  the true value is 4.82 d, and the ammonia is 15.7 mg/L, not 9.9. The formula is still right with the true age; the wastage must be cut to about 96 m³/d.
- All of muA and bA scale by 1.10757 per degree, so the minimum does too: 1.80 x 1.10757^10 = 5.00 d.

## Why failure takes days

With high ammonia, the most the nitrifiers can grow at 10 °C is 0.288 x 0.97 x 0.833 - 0.018 = 0.216 per day; the new wastage removes 0.25 per day. The stock therefore
shrinks by about 10 % a day at first (growth is slower while ammonia is low) and only 3 to 4 % a day later. At day 5 the ammonia is 4.7 mg/L, at day 10 9.9, at day 20 18.6, at day 60 32.5; the end state is 36.8.
An operator sees nothing alarming for the first week, and recovery is just as slow.

## Checks and limits

- An independent ASM1 written by hand in `final.py` (scipy, oxygen fixed at 2) gives the same ammonia to 0.001 mg/L at the three minima and the same failure days to 0.001 day.
- The constants are ASM1's (0.80, 0.05, K_NH 1.0, K_OA 0.4; temperature factor from the benchmark plants). A decay rate of 0.10 to 0.15 per day, which newer work favours, would lengthen every
  minimum. For design, use local values and a safety factor.
- ASM1 does not slow nitrification at low alkalinity. At 10 °C and 8 d the tank keeps 2.9 mmol/L of the sewage's 8, so pH is not an issue here, but it would be with softer water.
- Start from sludge that contains nitrifiers. With none in the tank and none in the sewage, ammonia stays near 38 mg/L at any sludge age: that is a steady state too.
