# Iron oxidation: answer

Run `python final.py` (~3 min; output in `final.out`). Model: `iron.yaml`. aquakin's checks: no unit problems (2 of 2 reactions fully checked), no conservation problems (Fe, electrons, charge).

**Rate constant (both jars, 20 C, [OH-] from pKw = 14.165): k = 2.07e14 +/- 0.07e14 L3/mol3/s (95 % 1.92-2.23e14).**
Jars alone give 2.10 and 2.05e14; a free [OH-] order fits as 1.97 +/- 0.08 (`scipy_check.py`). scipy with the closed form gives the same.
Literature 8e13 L2/mol2/atm/min = 8e13/60/1.38e-3 = 9.7e14 L3/mol3/s. My water is about 4.7 times slower (0.21x; 1.7e13 in literature units). That is far outside the fit error, equal to a 0.34 pH-unit error. Use the jar value. (With Kw = 1e-14 the same data give k = 9.7e13: compare k only with the same Kw.)

Raw 4.0 -> 0.3 mg/L Fe(II), pH held at 7.0, DO 9 mg/L. Ranges are 95 % from k only.

| Detention | 20 C | 10 C |
|---|---|---|
| plug flow | 159 min = 2.6 h (2.5-2.9) | 58 h (54-62) |
| one mixed tank | 755 min = 12.6 h (11.7-13.6) | 276 h (256-297) |
| 3 equal tanks, total | 252 min = 4.2 h (3.9-4.5) | 92 h (85-99) |

Consumed (3.7 mg Fe/L oxidized, either temperature, any basin): **0.53 mg O2/L; 6.6 mg/L alkalinity as CaCO3**; solids 7.1 mg/L as Fe(OH)3.

10 C is 22 times slower: 4.0x from the activation energy, 5.4x from Kw (pKw 14.53). Forgetting Kw would give 10.6 h plug flow, badly wrong.

**Confidence.** Good at 20 C for this water (arithmetic checked by hand; fit error 3.5 %). pH matters most: +/-0.1 unit changes times by a factor 1.6. pH is assumed held: 6.6 mg/L alkalinity use will lower it in poorly buffered water. 10 C is an extrapolation with no cold jar: +/-10 kJ/mol moves it about 15 %. Catalysis by solids is ignored. Practical reading: plain aeration at pH 7 will not do at 10 C; raise pH or use another oxidant, and run a cold jar test.
