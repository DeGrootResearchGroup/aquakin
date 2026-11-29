# The plant-wide nitrite level in a SHARON reactor

`sharon.py` runs the nitrite level (`../models/plantwide_nitrite.yaml`) in the
reactor of Hellinga et al. (1998): a stirred tank without sludge retention,
1.5 d residence time, fed digester centrate (1000 g NH4-N/m3). Run it as a
script (about 30 s).

Without sludge retention a group stays only if its net growth exceeds the
dilution rate, 1 / (1.5 d). Hellinga et al.'s reactor at 35 C kept the AOB and
lost the NOB, so ammonium was oxidized to nitrite only.

Against their lab reactor this one is aerated continuously, gets no methanol
(so no denitrification) and runs at a fixed pH of 7.4 (pH is a condition at
this level; Hellinga et al.'s 7.4 is the predicted year-average pH of their
full-scale design, not of the lab reactor).

## Results (reactor, after 60 days, g/m3)

| | NH4-N | NO2-N | NO3-N | AOB | NOB |
|---|---|---|---|---|---|
| 35 C | 400.8 | 569.0 | 0 | 82.2 | 0 |
| 20 C | 979.6 | 18.1 | 0 | 2.7 (washing out) | 0 |

## Why this is an example, not a test

The outcome depends on the aeration, not on Hellinga et al.'s mechanism:

- At 35 C with kLa 500 instead of 200 1/d, the reactor keeps its NOB and makes
  nitrate (981 g N/m3). The NOB lose at kLa 200 because oxygen limitation
  lets ammonium stay high, and its free ammonia (about 10 g NH3-N/m3)
  inhibits them; their maximum growth at 35 C is well above the dilution
  rate.
- At 20 C the AOB's maximum net growth (0.73 1/d) is above the dilution rate
  (0.67 1/d); they wash out only through oxygen limitation.

In Hellinga et al.'s reactor the residual ammonium is held by the alkalinity
(1.1 mol bicarbonate per mol ammonium, two protons per ammonium oxidized),
which sets the pH and the free ammonia and nitrous acid. A level with a fixed
pH cannot represent that; the chemistry level, which computes pH from the
state, is where a SHARON test belongs.
