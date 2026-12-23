# asm3_2step_n2o and asm3_2step_n2o_nhx

**Verified** rate by rate against Pocquet et al.'s two-pathway model, with
named departures. **Validated** on the batches its N₂O constants were fitted
to; misses independent data, in both directions, and Pocquet's own SBR cycles.

ASM3 with two-step nitrification (Kaelin et al. 2009) and the two-pathway
model of N₂O production by ammonium-oxidizing bacteria of Pocquet et al.
(2016): nitrifier denitrification, which reduces free nitrous acid (HNO₂) to
N₂O, and the hydroxylamine pathway. `asm3_2step_n2o_nhx` is the same model
with the first step of ammonia oxidation written on total ammonium. Part of
[Verification and validation](model_validation.md); `asmn_n2o`, which carries
the same N₂O pathways on ASMN, has [its own page](vv_asmn_n2o.md).

## What it is for

N₂O and NO from nitrification near the conditions the N₂O constants were
fitted at: nitritation at 28 °C, pH 8.3–8.6, DO 2 g O₂/m³. Away from them, fit
the N₂O constants to the plant's own data.

## Verification

The five AOB processes agree, rate, stoichiometric coefficient and dC/dt, with
an independent transcription of Pocquet et al. (2016), written before the
model file was read; the processes inherited from `asm3_2step` are checked on
[its page](vv_asm3_2step.md). The paper's matrix has no alkalinity, so the
model's is checked against each reaction's charge. Small departures, each
reproduced in the comparison: the temperature factor to six decimals, a
near-step ammonium switch at 10⁻⁹ rather than 10⁻¹² g N/m³, the AMO and HAO
rates as parameters set to µ/Y, and 273.15 K in the equilibria. Two departures
are deliberate:

- free nitrous acid and free ammonia are the acid and base fractions of
  nitrite and ammonium with Anthonisen et al. (1976)'s temperature-dependent
  equilibria, where Pocquet et al. give HNO₂ directly;
- in `asm3_2step_n2o_nhx`, ammonia oxidation is Monod in total ammonium
  (K = 0.7 g N/m³, as in the Sumo4N implementation of the same model), not in
  free ammonia, so that it does not wash the AOB out of a plant at a
  mainstream sludge age and pH.

## Validation

### In the literature

Pocquet et al. (2016) fitted the two-pathway model's N₂O constants to six
nitritation batches at 27.9 °C, NO and N₂O both measured (their Table 1 and
Fig. 2), and then compared it, without refitting, with 187 cycles of the
sequencing batch reactor the sludge came from (their Fig. 4). They report a
good prediction of the N₂O emissions as the nitrite level varied, and a
variation of the NO/N₂O ratio with nitrite that no single-pathway model could
describe. Those cycles were not used to fit any constant, but they are the
authors' own reactor and culture, so they test the constants across DO, pH and
six months, not across sludges. Their model
describes the ammonium-oxidizing bacteria only; here the two pathways sit in
ASM3 with two-step nitrification.

### In aquakin

On the batches the constants were fitted to (**own source** data), all three
N₂O models reproduce the emission factor's slope against HNO₂ within 15 % and
the highest-nitrite factor within 20 %. At the two lowest nitrite levels they
give 0.8–1.0 % against 0.12–0.16 % measured, as Pocquet's own model does.

```{figure} images/validation/n2o_emission_factor.png
:alt: N2O emission factor against HNO2, three models against measured
:width: 85%
```

The models give a third of the measured NO emissions.

Pocquet et al.'s SBR, 156 of the cycles (their Fig. 4 and SI Fig. S6, days
36–45 and 116–126), is run cycle by cycle at its mean DO and maximum HNO₂, and
three comparisons are kept apart (geometric means over each period):

- *Is it the same model* (ours against the authors' simulation)? For N₂O in
  the second period, yes (0.95, 0.91 and 0.83 for `asm3_2step_n2o`, `_nhx`
  and `asmn_n2o`); in the first, ours is 0.73–0.79 of theirs. NO in the second
  period is 1.7–1.8 times theirs for the two ASM3 models, which is not
  explained: it stays 1.4–1.9 times theirs over the NO transfer ratio, the
  feed and biomass ranges, constant air flow in place of DO control, and the
  counting of the cycle's end.
- *Does the published model fit its data*? Its N₂O is 0.78 and 1.55 of the
  measured in the two periods, its NO 0.91 and 1.24, and its slope against
  HNO₂ 0.67 of the measured: part of every N₂O miss below is the published
  model's.
- *Does ours fit the data*? N₂O is 0.57–0.62 and 1.29–1.47 of the measured,
  the slope 0.47–0.51; NO 1.1–1.4 and 2.1–2.2 for the ASM3 models. No rule
  passes.

```{figure} images/validation/n2o_sbr_cycles.png
:alt: N2O and NO emission factors against maximum HNO2 per SBR cycle, three models, the authors' simulation and measured
:width: 95%
```

On other laboratories' data, compared for the
[model catalogue](model_catalog.md) but not yet tests, the models also miss:

- Peng et al. (2014), 22.5 °C, DO 0.2–3 g O₂/m³: 2.4–6.4 times below the
  measured 2.4–10.6 %;
- Peng et al. (2015), nitrite 3–50 g N/m³: a third to twice measured, rising
  7–8 times with nitrite against about twice measured;
- Law et al. (2013), 33 °C, nitrite up to 1000 g N/m³: 53–67 % against about
  1 % measured.

## Calibration checks

Fitted to the batches' NO, two constants reach it, but the N₂O then falls
about 30 % short at high nitrite, and freeing more drives them to their
bounds: calibration cannot match the NO and the N₂O together.

## Limits

- The N₂O constants hold near Pocquet et al.'s conditions only.
- The misses on independent data go both ways, too low at Peng et al.'s low
  nitrite and far too high at Law et al.'s high nitrite, so no single scaling
  of the N₂O production fixes them.
- NO and N₂O cannot both be matched with one set of constants.
- On Pocquet's own SBR the N₂O is too low in one period and too high in the
  other, and the NO up to twice the measured.

## Sources

- Anthonisen, A.C., Loehr, R.C., Prakasam, T.B.S. & Srinath, E.G. (1976).
  Inhibition of nitrification by ammonia and nitrous acid. *J. Water Pollut.
  Control Fed.* 48(5), 835–852.
- Kaelin, D. et al. (2009). Extension of ASM3 for two-step nitrification and
  denitrification and its calibration and validation with batch tests and pilot
  scale data. *Water Res.* 43(6), 1680–1692.
- Pocquet, M., Wu, Z., Queinnec, I. & Sperandio, M. (2016). A two pathway model
  for N₂O emissions by ammonium oxidizing bacteria supported by the NO/N₂O
  variation. *Water Res.* 88, 948–959.
