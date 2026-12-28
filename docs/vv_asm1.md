# asm1

**Verified** against the BSM1 and BSM2 benchmarks to their published precision,
and rate by rate against an independent simulator.
**Validated in the literature** by full-scale calibrations judged sufficiently
accurate for their purpose (Gernaey et al. 2004). **Compared here** with one
of them, the Zele plant: the sludge production and mean effluent ammonium
match with the defaults and the authors' constants, the solids and effluent
COD with the authors' only; the ammonium over time misses.

IWA Activated Sludge Model No. 1 (Henze et al. 1987, in the form of Henze et
al. 2000), with the BSM temperature factors. Part of
[Verification and validation](model_validation.md).

## What it is for

COD removal, nitrification and denitrification in activated sludge. It has no
phosphorus, and no storage: for those see `asm2d` and `asm3`.
`asm1_ammonia_limitation` is a variant whose heterotrophs are limited by
ammonium.

## Verification

Rate by rate against an independent simulator (below), and against the IWA
benchmarks' published reference results, to the benchmarks'
own precision:

- BSM1 (Alex et al. 2008): the open-loop dry-weather week's flow-weighted
  effluent within 0.05 % of every published average, the aeration and pumping
  energy to every published digit;
  the closed-loop steady state within 0.01 % in every tank; and the scored week
  in dry, rain and storm weather, in open and closed loop, with the sludge
  production and the operational cost index within 0.03 % and the effluent
  quality index within 0.03 % (open loop) and 0.2 % (closed loop, where the
  published runs read noisy sensors and these ideal ones).
- BSM2 (Gernaey et al. 2014), with `adm1` as the digester: every key
  activated-sludge state within 1 %, the agreement the benchmark's own
  ring-test simulators reach.
- The benchmark units it runs in (the Takács settler and the primary
  clarifier) against independent transcriptions of their published equations,
  to rounding.

### Against another simulator

QSDsan (Li et al. 2022) is an independent open-source simulator that also
implements this model. With the same constants and states, all eight process
rates agree to round-off. The coefficients agree too, apart from two
conventions of QSDsan: it uses the exact oxygen equivalents of nitrogen (32/7
and 20/7) where aquakin has the 4.57 and 2.86 printed in the published matrix,
and exact atomic weights where the matrix has 12 and 14. Both are sound
readings of the model, and QSDsan has an option for the printed values. In BSM1 at steady state they move the nitrate by up to
0.7 %; with the printed values in both, every state of the five tanks, the
effluent and the return sludge agrees to 2 parts in a million. This compares
two implementations, so it is verification; it says nothing about how well the
model describes a plant.

## Validation

### In the literature

Gernaey et al. (2004) call ASM1 the reference activated sludge model, "in
many cases still the state of the art". Their table of full-scale plant
calibrations (their Table 3) lists three with ASM1 (Coen et al. 1996;
Hulsbeek et al. 2002, ASM1 or a general model; Petersen et al. 2002), each
calibrated to plant data and judged accurate enough for its purpose.

Of those three, Petersen et al. (2002) publish all their inputs: the Zele
plant (Belgium, municipal and industrial wastewater), six days sampled every
2 h at 10.5 °C. With seven constants recalibrated to those data, their ASM1
followed the effluent ammonium, readily biodegradable COD and nitrate (their
Figs 16–18) and described 94–100 % of the measured removal of COD, soluble
COD, TKN and ammonium (their Table 6). ASM1 is also the most commonly reported
activated sludge model in the literature (Hauduc et al. 2013).

### In aquakin

The Zele plant of Petersen et al. (2002), rebuilt from their published layout,
flows and sample-by-sample influent, is run twice over the six days: with the
shipped defaults (**independent** data: nothing was fitted to this plant) and
with the authors' calibrated constants (**own source**: seven of them were
fitted to these data). The plant's dissolved oxygen is not published; it is
held at 2 g O₂/m³, bracketed by runs at 1 and 3. One influent value is changed:
the particulate organic nitrogen, found by difference, comes out at −0.86 g N/m³ in
one of the 72 samples and is set to 0. The largest change of any steady or effluent
value, in either run, is 0.4 % of its peak (rounded).

What matches, each against a bar fixed before the first run (where two
numbers are given, the defaults' then the calibrated run's):

- the waste sludge, 12 % and 8 % above the plant's 19,535 kg COD;
- the aeration-tank solids, with the calibrated constants, 3.7 against
  4.0 g/L;
- the residence time, against the authors' tracer test;
- the mean effluent ammonium, 1.5 and 0.5 g N/m³ above the measured;
- the effluent readily biodegradable COD over time, with the calibrated
  constants, as closely as the authors' own simulation;
- the removal of total and soluble COD and of TKN.

What misses:

- the effluent ammonium over time: an RMS error of 2.1 g N/m³ with the
  calibrated constants, against the authors' 1.3;
- the ammonium removal, and the nitrifiers' share of the sludge (two thirds of
  the authors');
- with the defaults, the effluent readily biodegradable COD: about 1–2
  against 4–8 g COD/m³ measured (not one of the tested checks; the figure
  shows it).

The oxygen dominates the misses: at 1 g O₂/m³ the nitrifiers wash out, at 3
the ammonium bias changes sign. Neither run, nor the authors' own simulation,
follows the effluent ammonium or COD better than a constant at the measured
mean, so these data cannot show that the model's dynamics add skill. The
effluent nitrate cannot be tested without the plant's oxygen.

```{figure} images/validation/asm1_zele.png
:alt: effluent ammonium and readily biodegradable COD over six days at Zele, shipped defaults and the authors' constants against measured and the authors' simulation
:width: 100%

At an assumed 2 g O₂/m³ in the aerated tanks.
```

## Calibration checks

None.

## Limits

- No phosphorus and no storage products.
- The temperature factors are BSM's (the parameters are given at 20 °C); the
  half-saturation and switching constants do not vary with temperature.

## Sources

- Alex, J. et al. (2008). *Benchmark Simulation Model no. 1 (BSM1).* IWA Task
  Group report.
- Gernaey, K.V., van Loosdrecht, M.C.M., Henze, M., Lind, M. & Jørgensen, S.B.
  (2004). Activated sludge wastewater treatment plant modelling and simulation:
  state of the art. *Environ. Model. Softw.* 19(9), 763–783.
- Gernaey, K.V. et al. (2014). *Benchmarking of Control Strategies for
  Wastewater Treatment Plants.* IWA Scientific and Technical Report No. 23.
- Hauduc, H., Rieger, L., Oehmen, A. et al. (2013). Critical review of
  activated sludge modeling: state of process knowledge, modeling concepts, and
  limitations. *Biotechnol. Bioeng.* 110(1), 24–46.
- Henze, M., Gujer, W., Mino, T. & van Loosdrecht, M. (2000). *Activated Sludge
  Models ASM1, ASM2, ASM2d and ASM3.* IWA Scientific and Technical Report No.
  9.
- Li, Y., Zhang, X., Morgan, V.L., Lohman, H.A.C., Rowles, L.S., Mittal, S.,
  Kogler, A., Cusick, R.D., Tarpeh, W.A. & Guest, J.S. (2022). QSDsan: an
  integrated platform for quantitative sustainable design of sanitation and
  resource recovery systems. *Environ. Sci.: Water Res. Technol.* 8,
  2289–2303. Compared: QSDsan 1.5.5 with EXPOsan 1.5.5.
- Petersen, B., Gernaey, K., Henze, M. & Vanrolleghem, P.A. (2002). Evaluation
  of an ASM1 model calibration procedure on a municipal–industrial wastewater
  treatment plant. *J. Hydroinformatics* 4(1), 15–38.
