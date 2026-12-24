# asm3_2step_comammox

**Verified in part**: its inherited processes rate by rate, and its ammonium
affinity against Kits et al.'s measured range. **Validated** on the
pure-culture data that affinity came from; the rate misses at 37 °C.

[`asm3_2step`](vv_asm3_2step.md) with a complete nitrifier (comammox), which
oxidizes ammonium all the way to nitrate. Part of
[Verification and validation](model_validation.md).

## What it is for

Comammox alongside ammonium and nitrite oxidizers, where its high affinity for
ammonium matters, as at low ammonium.

## Verification

The processes inherited from `asm3_2step` agree to round-off with the
transcription of Kaelin et al. (2009). Kits et al. (2017) publish no process
matrix or rate expression for comammox, only its affinities: the one the model
takes from them, for total ammonium, is within their measured range. The
comammox growth rate, decay, oxygen affinity and yield are the model's own
choices and have no published value to verify.

## Validation

### In the literature

Mehrani et al. (2021) added comammox to a two-step nitrification model in
three ways and calibrated and validated each against long-term biomass washout
experiments in a laboratory reactor, at 12 and 20 °C. This model's structure is
their Model I: ammonium oxidized straight to nitrate in one process, with no
nitrite released and none taken up. Model I fitted slightly better than the
other two, though the authors say the data cannot yet choose between them. Its
rate expressions, in their supplement, have not been compared with this
model's, and their core model is ASM1, not ASM3.

### In aquakin

On **own source** data, Kits et al.'s pure culture at 37 °C: the apparent K_m
matches theirs, which shows the constant is on their basis (total ammonium) in
the right units. The rate does not: the model oxidizes ammonium 5.6 times
faster than measured, because its temperature correction, meant for about
10–30 °C, has no optimum.

## Calibration checks

```{figure} images/validation/comammox_kinetics.png
:alt: ammonium oxidation rate against total ammonium, shipped defaults and a fit against measured
:width: 85%

The fit reaches the data as closely as Kits et al.'s own curve only with µ_CMX
at 0.078 /d, below the literature range of 0.15–0.69 /d; held to that range,
it misses by 45 µM/h.
```

## Limits

- Not for rates at 37 °C: the temperature correction has no optimum.
- The comammox growth rate, decay, oxygen affinity and yield are unverified
  choices.

## Sources

- Kaelin, D. et al. (2009). *Water Res.* 43(6), 1680–1692.
- Kits, K.D., Sedlacek, C.J., Lebedeva, E.V. et al. (2017). Kinetic analysis of
  a complete nitrifier reveals an oligotrophic lifestyle. *Nature* 549(7671),
  269–272.
- Mehrani, M.-J., Lu, X., Kowal, P., Sobotka, D. & Mąkinia, J. (2021).
  Incorporation of the complete ammonia oxidation (comammox) process for
  modeling nitrification in suspended growth wastewater treatment systems. *J.
  Environ. Manage.* 297, 113223.
