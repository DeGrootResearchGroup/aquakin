# Answer

Files: `exercise.py` (students, 35 s with an empty cache), `solution.md`, `solution.png`, `final.py` (all solution numbers, about 70 s).

| T | min. sludge age, simulation | hand formula, S = 10 mg N/L | days to ammonia > 10 mg N/L, wastage doubled (8 d to 4 d) |
|---|---|---|---|
| 10 °C | 4.996 d | 4.996 d | 10.06 d |
| 15 °C | 2.998 d | 2.997 d | never (2.3 mg/L) |
| 20 °C | 1.798 d | 1.798 d | never (0.8 mg/L) |

Starting at 1.6 x the minimum instead: 10.1, 6.1 and 3.8 d. Nitrifiers gone completely below 4.64, 2.78, 1.67 d.

**Inputs and assumptions.** 1,000 m3/d, 40 mg N/L ammonia (given). Mine: 500 m3 tank, DO held at 2 mg/L, 280 mg/L COD, 7 mg/L organic N, ideal settler with no solids loss, wasting mixed
liquor, ASM1 defaults (muA 0.8, bA 0.05 at 20 C, theta 1.10757, K_NH 1, K_OA 0.4). "Holds" = steady effluent ammonia at most 10 mg N/L.

**How sure.** Very, for this model: hand formula and my own scipy ASM1 agree to 0.002 d and 0.001 mg/L; failure time also agrees at 0.001 d and does not move with a tighter tolerance.
Not a prediction for a real plant: bA and muA are textbook values, and a settler losing 0.2 % solids moves V/Qw from 5.00 to 5.19 d.
