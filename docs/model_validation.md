# Verification and validation

Two questions are kept apart for every shipped model:

| | Question | What counts |
|---|---|---|
| **Verification** | Is the published model implemented and solved correctly? | rate-by-rate checks against the paper's equations; closed forms; conservation checks; agreement with a published simulation (a benchmark such as BSM1 or BSM2, or the authors' own run) |
| **Validation** | Does the model describe reality, for its intended use? | comparison with measurements, only; each says whether the data are independent of the model's constants or the data they were fitted to |
| **Calibration check** | Can the model reach the data with constants in their published ranges? | neither; it explains a miss |

A model that has been validated in the literature passes that evidence to an
implementation verified against it, for the conditions it was tested in and
with calibration to your own plant as usual. So each model's page keeps apart
what others have shown (**In the literature**, with citations) and what aquakin
compares itself (**In aquakin**). A verified model with no measured comparison
here is not untested: it carries the published model's record.

## In short

- **Verified rate by rate** against an independent transcription of the
  paper's equations: `asm3`, `asm3_biop`, `asm2d_tud`, `asm3_2step` (and the
  inherited processes of `asm3_2step_anammox` and `asm3_2step_comammox`), and
  the elementary reactions of `ozone_bromate`. **Verified against a
  benchmark** to its precision: `asm1` and `adm1` (BSM1, BSM2).
- **Validated in the literature** (each page cites what was compared): `asm1`,
  by full-scale calibrations judged sufficiently accurate for their purpose
  (Gernaey et al. 2004); the others are listed as their pages are written.
- **Compared with measurements in aquakin, and met** on the data each one's
  constants came from: `ozone_bromate`, `wats_sewer`, `asm3`, `asm2d_tud`,
  `asm3_2step`, the anammox, comammox and N₂O models and calcite; `uv_h2o2`
  on independent data too. None yet follows a full-scale plant over time.
- **Compared with measurements in aquakin, and missed:** the N₂O models on
  independent data, and the `precipitation_metal_phosphate` models and
  `asm2d_chemp`'s chemistry on Szabó et al.'s chemical-P experiments (not yet
  tests).
- **No measured comparison here, and little published:**
  `asm1_ammonia_limitation`.

## Reading the results

A miss with the default constants is common and expected: wastewater models
are calibrated to the plant they describe. It is not, by itself, a sign of a
wrong implementation, which is why verification is answered separately. Where
a model misses, a **calibration check** fits a few of its constants, within
their published ranges, to the same data. If that closes the gap, the miss is
one of constants, and calibration to your own plant can close it; only a few
parameters usually need to change to calibrate an activated sludge model to
plant data (Gernaey et al. 2004). The misses that matter are the ones
calibration does not close.

The comparisons are the tests under `tests/validation/` (validation) and
`tests/unit/test_*_published_rhs.py` (rate-by-rate verification). Each figure
is drawn from the same test, with the same digitized data and the same set-up,
so a figure cannot show a case the tests do not run. Every shipped model that
declares its species' composition is also checked to conserve that COD,
nitrogen and phosphorus in every reaction (to 0.1 %). In the figures, measured
data are black markers with their error bars, and a paper's own simulation a
grey open marker. The default constants are a solid blue line, a paper's own
constants a dashed orange one, and a calibration check a dotted green one,
with its fitted values and standard errors (or "on its bound"). The source of
each figure's data is printed under it.

Validation data are of two kinds:

- **independent:** measurements the model's constants were not fitted to;
- **own source:** the data the constants were fitted to, in the paper the
  model or the constant comes from. Agreement here shows the model is
  implemented as published more than that it predicts.

## The models

Each model links to its page. "Here" is aquakin's own comparison.

| Model | Use it for | Verification | Validation |
|---|---|---|---|
| [`asm1`](vv_asm1.md) | COD and nitrogen removal; not phosphorus | **benchmark**: BSM1 and BSM2 to their published precision | in the literature: three full-scale calibrations judged fit for purpose (Gernaey et al. 2004); here: no measured comparison |
| [`asm3_2step_n2o`, `_n2o_nhx`](vv_asm3_2step_n2o.md) | N₂O near the calibration conditions | no rate-by-rate check yet | in the literature: the authors' own SBR (same reactor and culture); here: **own source** (Pocquet's batches); independent data missed |

## Sources

Gernaey, K.V., van Loosdrecht, M.C.M., Henze, M., Lind, M. & Jørgensen, S.B.
(2004). Activated sludge wastewater treatment plant modelling and simulation:
state of the art. *Environ. Model. Softw.* 19(9), 763–783.

```{toctree}
:hidden:

vv_asm1
vv_asm3_2step_n2o
```
