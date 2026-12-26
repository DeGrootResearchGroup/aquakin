# asmn_n2o

**Verified** rate by rate against Hiatt & Grady's ASMN and Pocquet et al.'s
two-pathway AOB, with named departures. **Validated** on the batches its N₂O
constants were fitted to; misses independent data, in both directions.

The Activated Sludge Model for Nitrogen (ASMN, Hiatt & Grady 2008), with its
heterotrophic denitrification through NO and N₂O, and the two-pathway N₂O
production of ammonium-oxidizing bacteria of Pocquet et al. (2016). Part of
[Verification and validation](model_validation.md); the same N₂O pathways on
ASM3 are on [their own page](vv_asm3_2step_n2o.md).

## What it is for

N₂O and NO from nitrification and denitrification near the conditions the N₂O
constants were fitted at. Away from them, fit the N₂O constants to the plant's
own data.

## Verification

Every process rate, stoichiometric coefficient and species' dC/dt agrees with
an independent transcription of Hiatt & Grady (2008) and Pocquet et al.
(2016), written before the model file was read. Deliberate differences, each
named in the test:

- the first AOB process has ASMN's switches and constants (free ammonia with
  substrate inhibition, inhibition by free nitrous acid), where Pocquet et al.
  have Monod switches;
- the AOB take ASMN's biomass nitrogen content, 0.086 g N/g COD, where Pocquet
  et al. have 0.07;
- processes R6 and R7 take the biomass nitrogen content times the growth less
  R14, where ASMN's Eqs 12 and 13 print that content times both; and the
  heterotrophs' maximum rate has the ammonia switch of its Eq. 19, which its
  Table 3 leaves out;
- exact electron factors (16/14, 8/14, 48/14) where the paper prints 1.143,
  0.571 and 3.43; acid and nitrite summing to total nitrite, where
  Anthonisen's equation leaves out a 1 (0.03 % at pH 7); and 273.15 K where
  the equilibria print 273.

## Validation

### In the literature

Hiatt & Grady (2008) proposed ASMN, and Pocquet et al. (2016) the two-pathway
AOB model (see [asm3_2step_n2o](vv_asm3_2step_n2o.md) for what they compared
it with). Their combination here is not published as such.

### In aquakin

On the batches the N₂O constants were fitted to (**own source** data), it
reproduces the emission factor's slope against HNO₂ within 15 % and the
highest-nitrite factor within 20 %, as the ASM3 models do. Its NO is a fifth
of measured. On Pocquet et al.'s own SBR cycles (a test, on the
[asm3_2step_n2o](vv_asm3_2step_n2o.md) page with the figure) its N₂O is 0.57
and 1.29 of the measured in the two periods and its NO a fifth to a third,
because its ammonia oxidation, slowed by free ammonia at these cycles' pH,
takes about twice as long. On other laboratories' data, compared for the
[model catalogue](model_catalog.md) but not yet tests, it misses as the ASM3
models do.

```{figure} images/validation/n2o_emission_factor.png
:alt: N2O emission factor against HNO2, three models against measured
:width: 85%
```

## Calibration checks

None for this model; the ASM3 form's NO calibration is on its page.

## Limits

- **Use it near 20 °C, or give it your plant's own rates.** Only the ammonia
  oxidizers' growth rate `muAOB` is corrected for temperature, and with it the
  oxidation of ammonia and hydroxylamine and both N₂O pathways. The growth of
  the heterotrophs (so all four denitrification steps) and of the nitrite
  oxidizers, every decay rate, the ammonia oxidizers' included, hydrolysis,
  ammonification and assimilative nitrate reduction stay at their 20 °C values:
  Hiatt & Grady (2008) describe a correction but do not print its coefficients.
  Temperature otherwise enters only through the free ammonia and free nitrous
  acid. In a cold plant or over a season, the ammonia oxidizers therefore slow
  while the rest of the sludge does not. For a plant at another temperature, set
  the uncorrected rate constants to their values there.
- The N₂O constants hold near Pocquet et al.'s conditions only, and the misses
  on independent data go both ways.
- Its ammonia oxidation follows ASMN's rate law, not Pocquet et al.'s.

## Sources

- Anthonisen, A.C., Loehr, R.C., Prakasam, T.B.S. & Srinath, E.G. (1976). *J.
  Water Pollut. Control Fed.* 48(5), 835–852.
- Hiatt, W.C. & Grady, C.P.L. Jr. (2008). An updated process model for carbon
  oxidation, nitrification, and denitrification. *Water Environ. Res.* 80(11),
  2145–2156.
- Pocquet, M., Wu, Z., Queinnec, I. & Sperandio, M. (2016). A two pathway model
  for N₂O emissions by ammonium oxidizing bacteria supported by the NO/N₂O
  variation. *Water Res.* 88, 948–959.
