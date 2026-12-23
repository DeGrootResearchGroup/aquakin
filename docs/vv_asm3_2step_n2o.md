# asm3_2step_n2o and asm3_2step_n2o_nhx

**Not yet verified rate by rate.** **Validated** on the batches its N₂O
constants were fitted to; misses independent data, in both directions.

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

No rate-by-rate check against Pocquet et al.'s equations yet. Two departures
from the paper are deliberate:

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
describe. Those cycles are the authors' own reactor and culture, so they are
not independent of the fit in the way another plant would be. Their model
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

The models give a third of the measured NO emissions. On independent data,
compared for the [model catalogue](model_catalog.md) but not yet tests, they
miss:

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
