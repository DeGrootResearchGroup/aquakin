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
  paper's equations: `asm2d`, `asm2d_tud`, `asm3`, `asm3_biop`, `asm3_2step`,
  `asmn_n2o`, `uv_h2o2`'s radical chemistry, `asm2d_chemp`, the inherited
  processes of `asm3_2step_anammox` and `asm3_2step_comammox`, the
  precipitation models' rate law (at 25 °C) and `ozone_bromate`'s elementary
  reactions. **Verified against a benchmark** to its precision: `asm1` and
  `adm1` (BSM1, BSM2). Not yet rate by rate: `asm1`, `adm1`, `wats_sewer` and
  `asm3_2step_n2o`.
- **Validated in the literature**, each page saying what was compared: `asm1`
  (full-scale calibrations judged fit for purpose, Gernaey et al. 2004),
  `asm3` (pilot and full-scale, Koch et al. 2000), the TUD bio-P model of
  `asm2d_tud` (full-scale, Meijer et al. 2001), `asm3_biop` (its authors'
  calibration), `asm3_2step` (its authors' pilot) and the two-pathway N₂O
  model (its authors' reactor). Little or nothing is published for the
  others' structure.
- **Compared with measurements in aquakin, and met** on the data each one's
  constants came from: `ozone_bromate`, `wats_sewer`'s sulfur, `asm3`,
  `asm2d_tud`, `asm3_2step`, the anammox, comammox and N₂O models and
  calcite; on independent data, `uv_h2o2` and two of `wats_sewer`'s carbon
  checks. None yet follows a full-scale plant over time.
- **Compared, and missed in part or whole:** `asm3_biop` (partial), the N₂O
  models on independent data, comammox's rate at 37 °C, and the
  `precipitation_metal_phosphate` models and `asm2d_chemp` on Szabó et al.'s
  chemical-P experiments.
- **No measured comparison here:** `asm1`, `asm2d` and `adm1` (each carries
  the published model's record, above), and `asm1_ammonia_limitation`, whose
  switch has none published.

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

Evidence **in the literature** is mostly full-scale calibration: a model
calibrated to a plant's data and then "unfalsified", which Gernaey et al.
(2004) define as judged "sufficiently accurate for its intended purpose … with
respect to the available data". Each model's page says what was compared.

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

The biofilm unit (the IWA benchmarks BM1 and BM3, and an analytical
solution), the plant units of the benchmarks and the plant-wide example models
are checked too, against benchmarks or the shipped models rather than
measurements.

Validation data are of two kinds:

- **independent:** measurements the model's constants were not fitted to;
- **own source:** the data the constants were fitted to, in the paper the
  model or the constant comes from. Agreement here shows the model is
  implemented as published more than that it predicts.

## The models

Each model links to its page. "Here" is aquakin's own comparison.

| Model | Use it for | Verification | Validation |
|---|---|---|---|
| [`asm1`](vv_asm1.md) | COD and nitrogen removal; not phosphorus | **benchmark**: BSM1, BSM2 | in the literature: three full-scale calibrations judged fit for purpose (Gernaey et al. 2004); here: no measured comparison |
| [`asm1_ammonia_limitation`](vv_asm1_ammonia_limitation.md) | ammonium-limited heterotrophs | against `asm1` on BSM1 | in the literature: none for its switch; here: no measured comparison |
| [`asm2d`](vv_asm2d.md) | nitrogen and biological phosphorus removal | rate by rate; **benchmark**: BSM1-P, ammonium up to 13 % off | in the literature: none of ASM2d itself held; here: no measured comparison |
| [`asm2d_tud`](vv_asm2d_tud.md) | metabolic bio-P (PHA, glycogen) | rate by rate | in the literature: full-scale, Hardenberg (Meijer et al. 2001); here: **own source**, laboratory SBR cycles |
| [`asm2d_chemp`](vv_asm2d_chemp.md) | ASM2d with iron dosing; not residual phosphate at neutral pH | rate by rate (precipitation at 25 °C); closed form | in the literature: little; here: compared, misses Szabó's jar tests |
| [`asm3`](vv_asm3.md) | storage-based COD removal | rate by rate | in the literature: pilot and full-scale (Koch et al. 2000); here: **own source**, Koch's batch tests |
| [`asm3_biop`](vv_asm3_biop.md) | bio-P with ASM3, for diluted municipal wastewater | rate by rate | in the literature: its authors' calibration (Rieger et al. 2001); here: compared, partial match |
| [`asm3_2step`](vv_asm3_2step.md) | nitrite as an intermediate | rate by rate | in the literature: its authors' pilot plant; here: **own source**, Kaelin's batch tests |
| [`asm3_2step_anammox`](vv_asm3_2step_anammox.md) | anammox stoichiometry and oxygen inhibition | inherited processes rate by rate; stoichiometry | in the literature: little; here: **own source**, Strous's enrichment |
| [`asm3_2step_comammox`](vv_asm3_2step_comammox.md) | comammox ammonium affinity; not rates at 37 °C | inherited processes rate by rate; affinity | in the literature: little; here: **own source**, Kits's culture, rate 5.6 times high |
| [`asm3_2step_n2o`, `_n2o_nhx`](vv_asm3_2step_n2o.md) | N₂O near the calibration conditions | not yet rate by rate | in the literature: the authors' own SBR; here: **own source**, Pocquet's batches; independent data missed |
| [`asmn_n2o`](vv_asmn_n2o.md) | N₂O with ASMN | rate by rate | in the literature: its parts, not the combination; here: **own source**, Pocquet's batches; independent data missed |
| [`adm1`](vv_adm1.md) | anaerobic digestion | **benchmark**: BSM2 digester | in the literature: none held yet; here: no measured comparison |
| [`precipitation_struvite_calcite`](vv_precipitation_struvite_calcite.md) | calcite and struvite | rate law at 25 °C; MINTEQA2 | in the literature: the framework's own titrations and aeration tests; here: **own source**, calcite titrations |
| [`precipitation_metal_phosphate`](vv_precipitation_metal_phosphate.md) (all three) | iron phosphate thermodynamics; not residual phosphate at neutral pH | rate law at 25 °C; closed form | in the literature: none of this structure; here: compared, misses Szabó's jar tests |
| [`uv_h2o2`](vv_uv_h2o2.md) | OH-radical removal in UV/H₂O₂ | rate by rate (radical chemistry); the authors' simulation | in the literature: the authors' laboratory reactor; here: **independent** (Wols) and own source (Liao & Gurol) |
| [`ozone_bromate`](vv_ozone_bromate.md) | bromate from ozonated bromide, pH 5–8.5 | elementary reactions rate by rate | in the literature: the authors' batches; here: **own source**, the same batches |
| [`wats_sewer`](vv_wats_sewer.md) | sulfide in sewers; carbon processes in part | not yet rate by rate | in the literature: a field study (Nielsen et al. 2008); here: **independent** (carbon, two checks) and own source (sulfide) |

## Sources

Gernaey, K.V., van Loosdrecht, M.C.M., Henze, M., Lind, M. & Jørgensen, S.B.
(2004). Activated sludge wastewater treatment plant modelling and simulation:
state of the art. *Environ. Model. Softw.* 19(9), 763–783.

```{toctree}
:hidden:

vv_asm1
vv_asm1_ammonia_limitation
vv_asm2d
vv_asm2d_tud
vv_asm2d_chemp
vv_asm3
vv_asm3_biop
vv_asm3_2step
vv_asm3_2step_anammox
vv_asm3_2step_comammox
vv_asm3_2step_n2o
vv_asmn_n2o
vv_adm1
vv_precipitation_struvite_calcite
vv_precipitation_metal_phosphate
vv_uv_h2o2
vv_ozone_bromate
vv_wats_sewer
```
