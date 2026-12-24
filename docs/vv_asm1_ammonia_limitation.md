# asm1_ammonia_limitation

**Verified in part**: against `asm1` on BSM1, where the two agree wherever
ammonium is ample. **No comparison with measurements here**, and none is
published for its switch.

`asm1` with heterotroph growth limited by ammonium, the nitrogen source for
cell synthesis: the nutrient-limitation term of commercial simulators, not
part of the published ASM1. Part of
[Verification and validation](model_validation.md).

## What it is for

Activated sludge where ammonium can run out, such as a nitrogen-deficient
industrial wastewater: there `asm1` grows heterotrophs on nitrogen the tanks
do not hold and drives ammonium negative.

## Verification

On the BSM1 plant (Alex et al. 2008), against the shipped `asm1`:

- with ammonium ample (the switch held off), its steady state is `asm1`'s in
  every state of every tank, to the steady solver's convergence;
- at the shipped half-saturation (0.05 g N/m³) the BSM1 tanks hold
  1.7–8.3 g N/m³ of ammonium, the switch is 0.97–0.99, and the nitrogen
  states move by under 0.1 %, as the closed form for the extra substrate
  gives;
- when the influent carries less nitrogen than heterotroph growth needs, it
  holds ammonium just above zero where `asm1` drives it negative.

Everything else is `asm1`'s: see [asm1](vv_asm1.md).

## Validation

### In the literature

No published data set isolates a heterotroph ammonium switch. The nearest,
Keskitalo et al. (2010), is a differently structured ASM1 on a
nutrient-deficient pulp-mill plant.

### In aquakin

No comparison with measurements here.

## Calibration checks

None.

## Limits

- Its one addition, the switch, is untested against measurements.

## Sources

- Alex, J. et al. (2008). *Benchmark Simulation Model no. 1 (BSM1).* IWA Task
  Group report.
- Keskitalo, J., la Cour Jansen, J. & Leiviskä, K. (2010). Calibration and
  validation of a modified ASM1 using long-term simulation of a full-scale pulp
  mill wastewater treatment plant. *Environ. Technol.* 31(5), 555–566.
