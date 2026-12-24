# Draft protocol: adm1 at shorter retention times (Izzett et al. 1992)

Status: **frozen 2026-12-24, unrun, awaiting the owner's approval.** Nothing has been run on these data. The measured results at 15, 12, 10 and 7 d have not been opened.

**Question.** Fitted at 20, 15 and 12 d, does `adm1` predict the digester at 10 and 7 d, better than assuming nothing changes?

**What it is not.** Laboratory digesters at steady state. It does not meet #1742 step 3 (full scale, over time), and it does not test failure or inhibition (section 6).

**Data.** Izzett et al. (1992), as printed in Sötemann et al. (2005), *Water SA* 31(4), Table 6. Stirred digester, 14 L liquid, 1 L headspace, 37 °C, primary sludge.

## 1. Feed (printed, all five retention times)

| | 20 d | 15 d | 12 d | 10 d | 7 d |
|---|---|---|---|---|---|
| Feed (L/d) | 0.7 | 0.93 | 1.17 | 1.4 | 2 |
| COD (g/L) | 42.6 | 42.4 | 39.2 | 40.7 | 43.3 |
| VFA (g COD/L) | 2.25 | 1.82 | 2.87 | 1.96 | 1.87 |
| TKN / ammonium (mg N/L) | 1171 / 244 | 1075 / 221 | 1028 / 235 | 1100 / 203 | 1105 / 196 |
| VSS (g/L) | 25.7 | 25.9 | 24.7 | 25.8 | 26.0 |
| Alkalinity (mg CaCO3/L) / pH | 56 / 5.28 | 82 / 5.42 | 90 / 5.2 | 81 / 5.34 | 80 / 5.34 |

The load rises from 2.1 to 6.2 g COD/L/d.

## 2. From printed feed to `adm1` inputs

| Input | How | Range if inferred |
|---|---|---|
| `S_ac` | Printed VFA, all as acetate | – |
| `S_IN` | Printed ammonium | – |
| `S_IC`, `S_cat`, `S_an` | Set so the model's own charge balance gives the printed pH and alkalinity | – |
| `X_I` | (1 − biodegradable share) x COD | Share is fitted (section 3) |
| `X_pr` | From measured organic nitrogen, less that held in the inerts | Follows `N_I` (fitted) |
| `X_ch`, `X_li` | The rest, lipid 55 % of it (Baquerizo et al. 2021, Table 5, primary sludge) | 35 and 70 % |
| Temperature | 37 °C in the gas and acid–base constants. Biological constants as at 35 °C | One run with all uptake rates x 1.15 (Siegrist 2002: 0.069 per °C) |

The lipid runs (35 and 70 %) and the uptake run (x 1.15) use the central fit. They are written down before scoring as a band around each prediction. **The verdict comes from the central run only.**

**A problem found on paper.** With the shipped nitrogen content of inerts, the inerts alone would hold all, or more than all, of the feed's organic nitrogen, leaving no protein. So `N_I` must be fitted.

This is a published choice, not a bug in aquakin. Rosen & Jeppsson (2006, section 3.1.1) raised `N_I` to 0.06 g N/g COD to match the inert nitrogen of BSM's ASM1; by their account the original ADM1 value was 0.002 kmol N/kg COD, which is 0.028 g N/g COD. aquakin's ASM1-to-ADM1 interface uses the same 0.06 on both sides, so it conserves nitrogen. aquakin has no function that builds an `adm1` feed from measured sludge; the mapping in this section is mine.

## 3. Constants to fit: four

| Constant | Range | Source of range | Shipped | Identified by |
|---|---|---|---|---|
| Hydrolysis rate, one value (`k_hyd_ch`, `_pr`, `_li`) | 0.05–10 1/d | Ikumi 2011 (0.05–0.61); Rosen & Jeppsson 2006 (10) | 10 | How COD removal changes from 20 to 12 d |
| Biodegradable share of feed COD | 0.53–0.72 | Inert 47 % for primary and 28 % for secondary sludge (Nopens, cited in Ozkan-Yucel 2010); Baquerizo 2021 measured 0.63–0.64 for primary. Batstone et al. 2009 is not used: its sludge was thermally hydrolyzed activated sludge | none; 0.64 used | The level of COD removal |
| `K_S_ac` | 0.04–0.15 kg COD/m3 | Siegrist 2002 (0.04); Rosen & Jeppsson 2006 (0.15) | 0.15 | Effluent VFA |
| `N_I` | 0.028–0.060 g N/g COD | Original ADM1 (0.028) and BSM2 (0.060), both from Rosen & Jeppsson 2006; Baquerizo 2021 found 0.038 | 0.060 | Ammonium released |

- `k_m_ac` stays at 8 1/d: three steady states cannot separate it from `K_S_ac`.
- Fitted to effluent COD, methane, VFA and ammonium at 20, 15 and 12 d: 12 numbers for 4 constants. Each is weighted by 10 % of its value, VFA by 50 %.
- A constant that ends on a bound, or with a standard error above half its value, is reported as not identified.
- **No constant or fraction from Sötemann et al. is used**, because they fitted all five retention times.

## 4. Four groups, and the trivial rule for each

The trivial rule uses only the mean of the three fitting points.

| Group | Quantity | Trivial prediction at 10 and 7 d | Pass at each point |
|---|---|---|---|
| 1 | Effluent COD | Same fraction removed | Within 10 % |
| 1 | Methane (as COD) | Same yield per COD fed | Within 10 % |
| 2 | Effluent VFA | Unchanged | Within a factor of 2, or within 50 mg COD/L |
| 3 | Effluent ammonium | Same share of organic N released | Within 10 % |
| 4 | pH | Unchanged | Within 0.15 |
| 4 | Alkalinity | Unchanged | Within 15 % |

Methane share is reported only: it hardly varies, so it cannot fail.

**Measurement error** is not printed. The one clue I have seen is the 20 d COD balance, which closes at 107 %; so 10 % for group 1 is about the size of the error. The other bars are my judgement. The balances at 10 and 7 d must be read with the results: if one is off by more than 10 %, group 1 at that point is reported, not scored, and is then judged on the other point alone; if both are off, it does not count.

## 5. Scoring

1. After the fit, commit the constants, the predictions at 10 and 7 d, and the trivial predictions, **before the two columns are opened**.
2. **Can it tell?** A group counts only if the fitted model and its trivial rule differ, at 7 d, by more than the pass bar, for at least one of its quantities. For VFA the bar is the wider of a factor of 2 and 50 mg COD/L. This is decided in step 1. The others are reported as "not a test".
3. A quantity passes if it is inside its bar at both points. In a group that counts, each quantity that could tell the two apart must also be nearer the measurement than the trivial rule at 7 d.
4. **A pair passes only if both its quantities pass.** One pass and one miss is a miss for the group, and the report names which failed.
5. Verdict, over the groups that count:
   - all pass, and at least two count: "predicts shorter retention times";
   - at least two pass, but not all: "partial", naming the misses;
   - otherwise: "misses";
   - fewer than two count: "no test".
6. The shipped defaults are run and reported beside it, **never scored**. They use a biodegradable share of 0.64 and the shipped `N_I`, so feed protein is set to zero wherever it would be negative. Zeroing it adds nitrogen that the feed did not have. That is stated next to the result.
7. One scoring. No change to bars, ranges or inputs afterwards.

## 6. What `adm1` could get wrong

- **VFA: the real risk.** Methanogens near their growth limit leave more acetate. By a rough hand calculation the shipped constants give about 45 mg COD/L at 20 d and 180 at 7 d; the lowest `K_S_ac` gives about 12 and 47. If the measured value stays flat, `adm1` misses. I know from Sötemann's text that residual VFA was low in general, though not the values.
- **Solids and gas.** With a slow fitted hydrolysis (0.25 1/d), conversion of the degradable part drops from 83 to 64 % between 20 and 7 d. With a fast one it hardly changes, and group 1 will then not count.
- **Ammonium** falls if less protein is broken down. **Alkalinity** follows it.

**Not exercised, so not claimed:** low-pH inhibition, hydrogen inhibition and digester failure. Free-ammonia inhibition is mild (roughly a quarter at 20 d) and changes little, so it is not tested either. That is why VFA stays in: it tests growth limitation, not inhibition.

## 7. Blindness and storage

- Seen: the feed, all results at 20 d, and the remark that VFA was low.
- A script gives the fitting columns only; whoever scores opens 10 and 7 d after step 1. Another session scoring would be cleaner still.
- Stored: the table's numbers with the citation. No PDF, no shipped default changed, no variant needed.

## For the owner

1. Are the bars and the verdict rule acceptable?
2. Is it right to record this as separate evidence, with step 3 left open?
