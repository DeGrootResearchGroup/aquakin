# Protocol: adm1 under a step in load (Siegrist et al. 2002, Fig. 9a)

Status: **frozen 2026-12-25, unrun.** The owner approved the pass marks and the fixed hydrolysis rate. Nothing has been run against the measurements; the rules were tried on made-up data only (section 3a). A fresh session, which wrote none of this, runs and scores it. No constant of aquakin changes, whatever the result.

**Data.** Siegrist, Vogt, Garcia-Heras & Gujer (2002), *Environ. Sci. Technol.* 36, 1113-1123.

A 28 L laboratory digester at 35 °C, retention time 17.5 d, then 8.7 d, then 5.3 d. Biogas, acetate and propionate over time (Fig. 9a).

**Question.** Fitted on the first two retention times, does `adm1` predict the third, better than assuming nothing changes?

**What it is not.** A full-scale test: it does not meet #1742 step 3. The paper's full-scale shock load (Fig. 10) is left out, because the composition of the industrial waste it used is not printed.

**Who has seen what.** The author of these rules has seen the figure and read the paper; whoever runs them has not. What the author knew is recorded with the result, not here.

## 1. Before any run

1. The author of the rules, not the fresh session, masks Fig. 9a into two images: up to the change to 5.3 d, and after it. The fresh session gets only the first. It keeps the axes with their numbers, so the axes' ranges are visible. The second stays closed until step 5 of section 5. The fresh session does not open the paper; everything else it needs is in this file.
2. Each curve is digitized twice, independently. The spread is recorded as the reading error. Only the measured points are read, not the paper's own simulated lines, which must not guide the fit.
3. A quantity with fewer than 4 measured points in a scoring window is reported, not scored.
4. If the reading error of a quantity is more than a quarter of the gap between the model's and the trivial prediction, that quantity is reported, not scored.

## 2. Feed

Printed averages for the raw sludge, not for the batch used in Fig. 9a:

| Printed | Value |
|---|---|
| Total COD | 40 g/L; about 42 g/L in Fig. 9a |
| Acetate / propionate | 1.5 / 0.7 g/L |
| Ammonium / total nitrogen | 0.4 / 1.6 g N/L |
| pH | 6.8, with practically no bicarbonate left |
| Split of COD | 40 % inert particulate, 30 % degradable particulate, 30 % already hydrolyzed |
| Hydrolysis products | amino acids 0.30, fatty acids 0.45, sugars 0.20, soluble inert 0.05 |

| `adm1` input | How |
|---|---|
| All concentrations | Printed averages x 42/40 |
| `S_ac`, `S_pro` | Printed, read as g of the acid: x 1.07 and x 1.51 to COD. If they were g COD, the values are lower; that is a sensitivity run |
| `S_aa`, `S_fa`, `S_su`, `S_I` | The already hydrolyzed COD less `S_ac` and `S_pro`, split 0.30 / 0.45 / 0.20 / 0.05 |
| `X_pr`, `X_li`, `X_ch`, `X_I` | The degradable particulate COD in the same split, its 0.05 going to `X_I`; plus the inert particulate COD |
| `S_IN` | Printed ammonium |
| `N_I` | **Not fitted.** Set so that the feed's nitrogen equals the printed total. It follows the fitted degradable share. By hand 0.034 g N/g COD at a share of 0.60. Outside 0.028-0.060: stop and report |
| `S_IC`, `S_cat`, `S_an` | `S_IC` = 0.001 kmol/m3; the ions set so the model's charge balance gives pH 6.8 |

Digester: 28 L liquid, headspace 2.8 L (not printed), total pressure 0.95 bar. Gas is compared dry at 25 °C, as Fig. 2 prints it unless Fig. 9a's axis says otherwise. Feed is taken as continuous (added every 30-60 min).

Start: steady state at 17.5 d. The paper does not say how long the digester had run.

## 3. Constants to fit: three; the hydrolysis rate is fixed

| Constant | Range | Source | Shipped |
|---|---|---|---|
| Degradable share of feed COD | 0.50-0.70 | Printed range for this sludge; half of it already hydrolyzed | none |
| `K_S_ac` | 0.04-0.15 kg COD/m3 | Paper's Table 3; BSM2 | 0.15 |
| `K_S_pro` | 0.02-0.10 kg COD/m3 | Paper's Table 3; BSM2 | 0.10 |

- **Hydrolysis rate: fixed at 0.25 1/d** for all three (the paper's Table 3, from its other experiments). It belongs with the paper's split of the feed, in which half of the degradable COD is already hydrolyzed.
- Fitted to all points of the 17.5 and 8.7 d periods. Weights: gas 10 % of the value; acids the larger of 50 % of the value and 20 mg COD/L. Each quantity's weights are divided by its number of points, so gas does not outvote the acids.
- Three starts. A constant on its bound, or with a standard error above half its value, is reported as not identified and is not reused elsewhere.
- Everything else stays as shipped: growth and decay rates, yields, inhibition constants.
- The paper's constants came from its other experiments, by the authors' account; Fig. 9a was their check. So using its table for the ends of the ranges does not leak the answer.

### 3a. Why three: a trial on made-up data

Digester data were made with `adm1` itself, assuming 20 d at each retention time, a point every 2 d, 5 % random error on gas and 20 % on the acids. No measured value was used.

| Fitted | True rate 0.25 | True rate 1 | True rate 5 |
|---|---|---|---|
| Four: correlation of rate with share | -0.98 | -0.92 | -0.96 |
| Four: standard error of the rate (as a factor) | 1.6 | 1.8 | 75 |
| Rate fixed: standard error of the share | 0.007 | 0.007 | 0.007 |

So 17.5 and 8.7 d cannot separate the rate from the share, as with Izzett. The acid constants are pinned to about 5 % either way.

Then the constants were refitted to the made-up data and 5.3 d predicted. Ratio to the made-up truth, over 15 trials with the rate fixed at 0.25 or fitted, true rates 0.25 to 5:

| Quantity at 5.3 d | `adm1`, when it is right | Trivial rule |
|---|---|---|
| Gas, mean | 0.89-1.03 | 1.04-1.13 |
| Acetate, mean / highest | 0.74-1.04 / 0.71-1.04 | 0.30-0.39 / 0.38-0.48 |
| Propionate, mean / highest | 0.92-1.00 / 0.88-1.00 | 0.41-0.44 / 0.49-0.60 |

A wrong fixed rate costs up to 11 % on gas and 30 % on acetate, and the share absorbs part of it (0.66-0.70 instead of 0.60). Most trials used mid-range acid constants, the last few the lowest allowed; real errors that persist, such as a feed batch unlike the average, are not in it.

**Check before predicting.** The paper prints pH 7.0-7.3, ammonium 600-900 mg N/L and alkalinity 50-70 mM for these digesters. If the fitted model at 17.5 d is outside pH 6.8-7.5, or its ammonium outside 500-1000 mg N/L, stop and report: the feed is wrong, and there is no test.

## 4. Quantities, bars, trivial rule

Scoring window: from the change to 5.3 d to the last measured point.

| Group | Quantity | Trivial prediction | Pass |
|---|---|---|---|
| Gas | Mean gas flow | Same gas per COD fed as over the 8.7 d period | Within 10 % |
| Acetate | Mean, and highest value | Mean and highest of the 8.7 d period | Each within a factor of 1.5 |
| Propionate | Mean, and highest value | Same | Same |

**Why a factor of 1.5.** By the trial, `adm1` lands inside it when it is right, and "nothing changes" lands outside it (it is 1.7 to 3.3 times too low). So the test can be passed and can be failed. There is no absolute allowance; the reading-error rule in section 1 covers very low values.

Gas is the weak group. The model and the trivial rule differ by 9 to 17 %, close to the 10 % bar, so it may not count; and if the true hydrolysis is fast, `adm1` could just miss the bar through the fixed rate alone. Expect the two acids to decide the test.

The model runs from the steady state at 17.5 d through the changes at the times read from the first image, and its prediction is stored to the end of the figure's time axis. For step 4 of section 5 the model and the trivial rule are compared over that whole stretch; they are scored over the measured one.

If the fitted model washes out at 5.3 d, that is its prediction: it is scored as it comes out, not stopped.

The model's "highest" is taken at the times of the measurements, not between them. Means are by trapezoid over the measured times, for model and data alike.

## 5. Order of work and verdict

1. Freeze this file; record its hash.
2. Digitize the first image; fit.
3. Commit the constants, the prediction at 5.3 d, the sensitivity runs and the trivial prediction.
4. **Can it tell?** A group counts only if model and trivial rule differ by more than the bar in at least one of its quantities. Decided here, before opening the second image.
5. Open the second image; digitize; score once.
6. A group passes if every quantity in it is inside its bar, and each quantity that could tell the two apart is nearer the measurement than the trivial rule.
7. Verdict, over the groups that count: all pass and at least two count, "predicts it"; at least two pass but not all, "partial", naming the misses; otherwise "misses"; fewer than two count, "no test".
8. The shipped constants, with a degradable share of 0.60, are run beside it and never scored. No change to bars, ranges or inputs after step 1. A choice these rules leave open is settled and written down before step 5.

Sensitivity runs, written down before scoring: hydrolysis rate at 0.5 and 10 1/d with the other three refitted; all of the degradable COD as particulate; acids read as g COD. They show how far the prediction rests on a choice. **They are never a second chance: the verdict comes from the central run alone, even if one of them fits better.**

## 6. What it could show

- Growth limitation near washout. At 5.3 d the acetate users must grow at about 0.2 1/d, against about 0.4 at most before inhibition, so acetate should rise clearly. That is a real risk for the model.
- Ammonia inhibition is active (600-900 mg N/L) but hardly changes, so it is not tested. Neither is low pH.
- Izzett already showed `adm1` leaving too much acid at steady state in another digester. This test asks about a different sludge and about change over time. It must not be adjusted because of that result.
