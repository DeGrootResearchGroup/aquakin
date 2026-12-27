# Verification and validation

Two questions are kept apart for every shipped model:

| | Question | What counts |
|---|---|---|
| **Verification** | Is the published model implemented and solved correctly? | rate-by-rate checks against the paper's equations; closed forms; conservation checks; agreement with a published simulation (a benchmark such as BSM1 or BSM2, or the authors' own run) or with an independent simulator |
| **Validation** | Does the model describe reality, for its intended use? | comparison with measurements, only; each says whether the data are independent of the model's constants or the data they were fitted to |
| **Calibration check** | Can the model reach the data with constants in their published ranges? | neither; it explains a miss |

A model that has been validated in the literature passes that evidence to an
implementation verified against it, for the conditions it was tested in and
with calibration to your own plant as usual. So each model's page keeps apart
what others have shown (**In the literature**, with citations) and what aquakin
compares itself (**In aquakin**). A verified model with no measured comparison
here is not untested: it carries the published model's record.

## In short

- **Verified** rate by rate against the published equations, except `asm1`
  and `adm1` (against the BSM benchmarks, and rate by rate against another
  simulator) and `asm1_ammonia_limitation`
  (against `asm1`). In part only: `adm1` (35 °C),
  `uv_h2o2`'s radical chemistry, `ozone_bromate`'s lumped reactions,
  `wats_sewer` without its pH, the precipitation rate law (25 °C) and the
  anammox and comammox additions; the N₂O models with named departures.
- **Validated in the literature** at pilot or full scale: `asm1`, `asm3`,
  `asm2d_tud`, `asm3_biop`, `asm3_2step` and `adm1`; in laboratory reactors,
  the two-pathway N₂O model and comammox's structure.
- **Compared with measurements here, and met:** the models marked **own
  source** below, on the data their constants came from; `uv_h2o2` and part of
  `wats_sewer` also on independent data.
- **Compared, and missed:** at full scale, `asm1`'s ammonium dynamics (and
  its effluent COD with the defaults), `asm2d_tud` (defaults at Hardenberg,
  any set at Holten) and `uv_h2o2`'s H₂O₂ use; the N₂O models away from their
  batches; part of `asm3_biop`; comammox at 37 °C; `ozone_bromate` in
  low-bromide water; `adm1` in laboratory digesters at short retention times
  (fatty acids and pH in one, propionate in another); and the iron chemistry of `asm2d_chemp` and the
  metal-phosphate models.
- **No measured comparison here yet:** `asm2d` and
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

Evidence **in the literature** is mostly full-scale calibration: a model
calibrated to a plant's data and then judged "sufficiently accurate for its
intended purpose … with respect to the available data" (Gernaey et al. 2004).
Each model's page says what was compared.

The comparisons are the tests under `tests/validation/` (validation) and
`tests/unit/test_*_published_rhs.py` (rate-by-rate verification), with
`tests/unit/test_qsdsan_rates.py` for the recorded results of the independent
simulator QSDsan. Each figure
is drawn from the same test, with the same digitized data and the same set-up,
so a figure cannot show a case the tests do not run. Where a comparison uses a
paper's own constants for an activated sludge model or `wats_sewer`, they are
mostly one of the [published parameter sets](parameter_sets.md), which you can
load by name. Every shipped model that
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
| [`asm1`](vv_asm1.md) | COD and nitrogen removal; not phosphorus | **benchmark**: BSM1, BSM2; rate by rate against another simulator | in the literature: three full-scale calibrations judged fit for purpose (Gernaey et al. 2004); here: compared with one (Zele), partial: sludge production and mean ammonium match with the defaults, solids and effluent COD only with the authors' constants; ammonium over time misses |
| [`asm1_ammonia_limitation`](vv_asm1_ammonia_limitation.md) | ammonium-limited heterotrophs | against `asm1` on BSM1 | in the literature: none for its switch; here: no measured comparison |
| [`asm2d`](vv_asm2d.md) | nitrogen and biological phosphorus removal | rate by rate; **benchmark**: BSM1-P, ammonium up to 13 % off | in the literature: none found of ASM2d's own structure; here: no measured comparison |
| [`asm2d_tud`](vv_asm2d_tud.md) | metabolic bio-P (PHA, glycogen); check nitrification | rate by rate | in the literature: full-scale, Hardenberg (Meijer et al. 2001); here: **own source**, laboratory SBR cycles and Hardenberg with the authors' constants (8 of 9); defaults 2 of 9; does not nitrify at Holten |
| [`asm2d_chemp`](vv_asm2d_chemp.md) | ASM2d with iron dosing; not residual phosphate at neutral pH | rate by rate (precipitation at 25 °C); closed form | in the literature: a related model with adsorption, at pilot scale; here: compared, misses Szabó's jar tests |
| [`asm3`](vv_asm3.md) | storage-based COD removal | rate by rate | in the literature: pilot and full-scale (Koch et al. 2000); here: **own source**, Koch's batch tests |
| [`asm3_biop`](vv_asm3_biop.md) | bio-P with ASM3, for diluted municipal wastewater | rate by rate | in the literature: its authors' calibration (Rieger et al. 2001); here: compared, partial match |
| [`asm3_2step`](vv_asm3_2step.md) | nitrite as an intermediate | rate by rate | in the literature: its authors' pilot plant; here: **own source**, Kaelin's batch tests |
| [`asm3_2step_anammox`](vv_asm3_2step_anammox.md) | anammox stoichiometry and oxygen inhibition | inherited processes rate by rate; stoichiometry | in the literature: none found of this combination; here: **own source**, Strous's enrichment |
| [`asm3_2step_comammox`](vv_asm3_2step_comammox.md) | comammox ammonium affinity; not rates at 37 °C | inherited processes rate by rate; affinity | in the literature: its structure in a laboratory reactor (Mehrani et al. 2021); here: **own source**, Kits's culture, rate 5.6 times high |
| [`asm3_2step_n2o`, `_n2o_nhx`](vv_asm3_2step_n2o.md) | N₂O near the calibration conditions | rate by rate (the AOB processes) | in the literature: the authors' own SBR; here: **own source**, Pocquet's batches; independent data and Pocquet's SBR missed |
| [`asmn_n2o`](vv_asmn_n2o.md) | N₂O with ASMN | rate by rate | in the literature: its parts, not the combination; here: **own source**, Pocquet's batches; independent data and Pocquet's SBR missed |
| [`adm1`](vv_adm1.md) | anaerobic digestion | **benchmark**: BSM2 digester steady state; rate by rate against another simulator | in the literature: two full-scale digesters, default constants (Shang et al. 2005); here, in two laboratory digesters, fitted at longer retention times: methane and alkalinity met at 10 and 7 days, effluent COD (at 7 days), fatty acids and pH missed; gas and acetate met at 5.3 days, propionate missed |
| [`precipitation_struvite_calcite`](vv_precipitation_struvite_calcite.md) | calcite and struvite | rate law at 25 °C; MINTEQA2 | in the literature: the framework's own titrations and aeration tests; here: **own source**, calcite titrations |
| [`precipitation_metal_phosphate`](vv_precipitation_metal_phosphate.md) (all three) | iron phosphate thermodynamics; not residual phosphate at neutral pH | rate law at 25 °C; closed form | in the literature: none found of this structure; here: compared, misses Szabó's jar tests |
| [`uv_h2o2`](vv_uv_h2o2.md) | OH-radical removal in UV/H₂O₂ | rate by rate (radical chemistry); the authors' simulation | in the literature: the authors' laboratory reactor; here: **independent** (Wols) and own source (Liao & Gurol); at full scale (Audenaert) its H₂O₂ consumption misses, radical chemistry untested |
| [`ozone_bromate`](vv_ozone_bromate.md) | bromate from ozonated bromide, pH 5–8.5; not low-bromide water, nor natural water unchecked | elementary reactions and ozone decay rate by rate | in the literature: the authors' batches; here: **own source**, the same batches, bromate about a fifth high |
| [`wats_sewer`](vv_wats_sewer.md) | sulfide in sewers; carbon processes in part | rate by rate, except the pH | in the literature: a field study (Nielsen et al. 2008); here: **independent** (carbon, two checks) and own source (sulfide) |

## Sources

- Gernaey, K.V., van Loosdrecht, M.C.M., Henze, M., Lind, M. & Jørgensen, S.B.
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
