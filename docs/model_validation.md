# Model validation

This page shows how each shipped model compares with published data, and
keeps two questions apart:

- **Is it implemented as published?** Does the code compute what the source
  paper's model computes?
- **Does it describe the data?** With its default constants, how close does
  it come to measurements?

## In short

- **Implemented as published, checked rate by rate or to a benchmark's
  precision:** `asm1` and `adm1` (the IWA benchmarks BSM1 and BSM2), `asm3`
  (every rate against an independent transcription of ASM3), `asm2d_tud`'s
  PAO rates, and calcite in `precipitation_struvite_calcite`. The other models
  are checked in part, or only through how well they describe their data.
- **Compared with plant or field data:** only `wats_sewer`, on sulfide formed
  in a force main (its carbon processes are checked, at two points only,
  against laboratory data). Every other comparison is with laboratory
  batches, pilot or enrichment reactors, or a benchmark simulation; none yet
  follows a full-scale plant over time.
- **Not validated** (no comparison with measurements that the model passes):
  `asm1_ammonia_limitation`, `asm3_biop`, `asm2d_chemp` and the three
  `precipitation_metal_phosphate` models. `asm1`, `asm2d` and `adm1` are
  compared with benchmark simulations only.

The tables [at a glance](#at-a-glance) give each model's evidence, where it was
tested and how close it came; each family's page has the figures.

## Reading the comparisons

A "no" to the second question is common and expected. Wastewater models are
normally calibrated to the plant they describe, so a miss with the default
constants is not, by itself, a sign of a wrong implementation. Nor does a miss
that calibration closes prove the implementation right, which is why the first
question is answered separately; independent checks of every model against its
paper are being added (#1739), and `asm3`'s agrees to round-off. Where a model
misses, a **calibration check** fits a few of its constants, within their published
ranges, to the same data. If that closes the gap, the miss is one of constants,
and calibrating to your own plant will deal with it. The misses that matter are
the ones calibration does not close:

- the N₂O models cannot match the measured NO and N₂O together;
- the iron-phosphate models lack the adsorption that sets residual phosphate
  at neutral pH;
- `asm3_biop`'s anaerobic phase levels off where the model does not;
- `asm3`'s storage plateau on fermentation products (Koch Fig. 3) is reached
  only with a growth rate on its bound.

The comparisons are the validation tests under `tests/validation/`. The
figures are drawn from those same tests, with the same digitized data and the
same simulation set-up, so a figure cannot show a case the tests do not run.
Every shipped model that declares its species' composition is also checked to
conserve that COD, nitrogen and phosphorus in every reaction (to 0.1 %). The models themselves
are described in the [model catalogue](model_catalog.md).

## Evidence levels

- **Independent data:** measurements the model's constants were not fitted to.
- **Own source data:** the data the constants were fitted to, in the paper the
  model or the constant comes from. Agreement here shows the model is
  implemented as published more than that it predicts.
- **Benchmark only:** a published simulation or reference implementation, not
  measurements.
- **Not validated:** no comparison with measurements that the model passes.

## At a glance

Agreement is with the default constants unless the row says otherwise.

**[Oxidation chemistry and sewers](validation_oxidation_sewers.md)**

| Model | Use it for | Evidence; tested at | Agreement |
|---|---|---|---|
| `uv_h2o2` | OH-radical removal in UV/H₂O₂; not for direct photolysis of the target | **independent** (Wols) and **own source** (Liao & Gurol); 254 nm lab batch and CSTR, pH 6–8.2 | within the measured error at two doses, 6 % high at the third; carbonate case within 8 % on average |
| `ozone_bromate` | bromate from ozonated bromide; not for waters far from pH 5–8.5 | **own source**; 20 °C lab batches, pH 5.2–8.5 | ozone decay 0.69–1.00 of measured; bromate 0.90–1.27 |
| `wats_sewer` | sulfide formation and oxidation in sewers; of the carbon processes, only the biofilm's order in DO and the recovery after an anaerobic period are tested | **independent** (carbon, two checks only: Bjerre; Tanaka & Hvitved-Jacobsen) and **own source** (sulfide); 20 °C, pH 7.6–8, field and lab | formation within the published class spread; default class gives a third of this catchment's rate; biofilm order in DO within the measured range, its rate 1.3–2.4× high |

**[Activated sludge](validation_activated_sludge.md)**

| Model | Use it for | Evidence; tested at | Agreement |
|---|---|---|---|
| `asm1` | COD and nitrogen removal; not for phosphorus | **benchmark only**; BSM1 and BSM2 plants, 15 °C | BSM1 effluent within 0.05 %; BSM2 states within 1 % |
| `asm1_ammonia_limitation` | ammonium-limited heterotrophs | **not validated**; BSM1, against `asm1` only | equals `asm1` where ammonium is ample |
| `asm3` | storage-based COD removal | **own source** (Koch's set); Swiss batch tests, 10–20 °C | Koch's set within the data's scatter; defaults 3–4 times it |
| `asm3_biop` | bio-P with ASM3; not for the anaerobic phase without calibration | **not validated**; one batch, anaerobic phase | default P release about twice measured; calibration closes it only in part |
| `asm2d` | N and P removal plants | **benchmark only**; BSM1-P plant, 15 °C | effluent solids within 0.1 g/m³; ammonium 11–13 % high |
| `asm2d_tud` | metabolic bio-P (PHA, glycogen) | **own source** (partly); lab SBRs, 20–25 °C, pH 7 | anaerobic plateaus within 10 %; 10–30 % misses elsewhere, all closed by calibration |
| `asm2d_chemp` | ASM2d with iron dosing; not for residual phosphate at neutral pH | **not validated**; closed form at pH 4–7, 25 °C; Szabó's ferric jar tests, 20 °C | consistent with the closed form to 0.07 in saturation index; residual phosphate a median 28 times measured |

**[Nitrogen](validation_nitrogen.md)**

| Model | Use it for | Evidence; tested at | Agreement |
|---|---|---|---|
| `asm3_2step` | nitrite as an intermediate; not for short sludge ages above 20 °C uncalibrated | **own source**; batch, 8–30 °C | AOB growth 1.4–1.5 times measured, NOB 0.8–0.9 times |
| `asm3_2step_anammox` | anammox stoichiometry and O₂ inhibition | **own source**; 32–33 °C enrichment | each conversion within 2 s.d. |
| `asm3_2step_comammox` | comammox ammonium affinity; not for rates at 37 °C | **own source**; pure culture, 37 °C | K_m within 2 s.d.; maximum rate 5.6 times measured |
| `asm3_2step_n2o`, `_n2o_nhx`, `asmn_n2o` | N₂O near the calibration conditions; not for N₂O elsewhere without calibration | **own source**; batch, 27.9 °C, pH 8.3–8.6; **independent** data missed | slope within 15 %; 2.4–6.4 times low on independent data |

**[Digestion and precipitation](validation_digestion_precipitation.md)**

| Model | Use it for | Evidence; tested at | Agreement |
|---|---|---|---|
| `adm1` | anaerobic digestion | **benchmark only**; BSM2 digester, 35 °C | steady state within 0.3–0.5 % |
| `precipitation_struvite_calcite` | calcite and struvite | **own source** (calcite), **benchmark only** (struvite); 25 °C, pH 6–11.9 | calcite within the paper's 95 % bound; struvite within 0.08 pPs, with and without ion pairs |
| `precipitation_metal_phosphate` (all three) | iron phosphate thermodynamics; not for residual phosphate at neutral pH | **not validated**; closed form at pH 4–7, 25 °C; Szabó's ferric jar tests, 20 °C | consistent with the closed form to 0.07 in log P; residual phosphate off by a factor of 4.3 (power-law form) to a median 28 (bounded form) |

In the figures, measured data are black markers with their error bars, and a
paper's own simulation a grey open marker. The default constants are a solid
blue line, a paper's own constants a dashed orange one, and a calibration
check a dotted green one, with its fitted values and standard errors (or "on
its bound"). The source of each figure's data is printed under it.

The biofilm unit (IWA benchmarks BM1 and BM3, and an analytical solution) and
the plant-wide example models (against the shipped models) are checked too,
not against measurements.
