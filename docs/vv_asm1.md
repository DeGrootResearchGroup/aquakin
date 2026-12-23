# asm1

**Verified** against the BSM1 and BSM2 benchmarks to their published precision.
**Validated in the literature** by full-scale calibrations judged sufficiently
accurate for their purpose (Gernaey et al. 2004); not yet compared with
measurements here.

IWA Activated Sludge Model No. 1 (Henze et al. 1987, in the form of Henze et
al. 2000), with the BSM temperature factors. Part of
[Verification and validation](model_validation.md).

## What it is for

COD removal, nitrification and denitrification in activated sludge. It has no
phosphorus, and no storage: for those see `asm2d` and `asm3`.
`asm1_ammonia_limitation` is a variant whose heterotrophs are limited by
ammonium.

## Verification

Against the IWA benchmarks' published reference results, to the benchmarks'
own precision:

- BSM1 (Alex et al. 2008): the open-loop dry-weather week's flow-weighted
  effluent within 0.05 % of every published average, the aeration and pumping
  energy to every published digit, and the sludge production within 0.18 %;
  the closed-loop steady state within 0.01 % in every tank.
- BSM2 (Gernaey et al. 2014), with `adm1` as the digester: every key
  activated-sludge state within 1 %, the agreement the benchmark's own
  ring-test simulators reach.
- The benchmark units it runs in (the Takács settler and the primary
  clarifier) against independent transcriptions of their published equations,
  to rounding.

No rate-by-rate check against Henze et al.'s matrix yet.

## Validation

### In the literature

Gernaey et al. (2004) call ASM1 the reference activated sludge model, "in
many cases still the state of the art". Their table of full-scale plant
calibrations (their Table 3) lists three with ASM1 (Coen et al. 1996;
Hulsbeek et al. 2002, ASM1 or a general model; Petersen et al. 2002), each
calibrated to plant data and then "unfalsified": judged "sufficiently accurate
for its intended purpose … with respect to the available data". They note
that only a few parameters usually need to change to calibrate such a model to
plant data.

Of those three, Petersen et al. (2002) publish all their inputs: the Zele
plant (Belgium, municipal and industrial wastewater), six days sampled every
2 h at 10.5 °C. With seven constants recalibrated to those data, their ASM1
followed the effluent ammonium, readily biodegradable COD and nitrate (their
Figs 16–18) and described 94–100 % of the measured removal of COD, soluble
COD, TKN and ammonium (their Table 6). ASM1 is also the most commonly reported
activated sludge model in the literature (Hauduc et al. 2013).

### In aquakin

No comparison with measurements here.

## Calibration checks

None.

## Limits

- No phosphorus and no storage products.
- The temperature factors are BSM's (the parameters are given at 20 °C); the
  half-saturation and switching constants do not vary with temperature.

## Sources

Alex, J. et al. (2008). *Benchmark Simulation Model no. 1 (BSM1).* IWA Task
Group report. Gernaey, K.V., van Loosdrecht, M.C.M., Henze, M., Lind, M. &
Jørgensen, S.B. (2004). Activated sludge wastewater treatment plant modelling
and simulation: state of the art. *Environ. Model. Softw.* 19(9), 763–783. Gernaey, K.V. et al. (2014). *Benchmarking of Control Strategies
for Wastewater Treatment Plants.* IWA Scientific and Technical Report No. 23.
Hauduc, H., Rieger, L., Oehmen, A. et al. (2013). Critical review of activated
sludge modeling: state of process knowledge, modeling concepts, and
limitations. *Biotechnol. Bioeng.* 110(1), 24–46. Henze, M., Gujer, W., Mino,
T. & van Loosdrecht, M. (2000). *Activated Sludge Models ASM1, ASM2, ASM2d and
ASM3.* IWA Scientific and Technical Report No. 9. Petersen, B., Gernaey, K.,
Henze, M. & Vanrolleghem, P.A. (2002). Evaluation of an ASM1 model
calibration procedure on a municipal–industrial wastewater treatment plant.
*J. Hydroinformatics* 4(1), 15–38.
