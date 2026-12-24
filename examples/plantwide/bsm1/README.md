# The plant-wide core on BSM1

`bsm1_comparison.py` runs the plant-wide core (`../models/plantwide_core.yaml`)
and the shipped `asm2d` on BSM1 (`aquakin.plant.bsm.build_bsm1`, open loop)
with BSM1's constant dry-weather influent, and prints tank 5 at each steady
state: every plant-wide and ASM2d figure in the tables below (about 15 minutes).

The benchmark table uses BSM1's own settler, the ten-layer Takács model with its
minimum-flux rule. Everything else (the comparison with ASM2d, the nitrite
level's oxygen half-saturation and the tests) uses the ideal clarifier, which
solves faster. The settler moves no concentration of NH4-N, NO2-N or NO3-N in
the benchmark table by more than 0.08 g N/m3.

## The benchmark

BSM1's published open-loop steady state (Alex et al. 2008), ASM1 at 15 C,
tank 5, g/m3: NH4-N 1.733, NO3-N 10.415, O2 0.491, heterotrophs 2559.3,
autotrophs 149.8, SS 0.889; the benchmark's implementation at Lund University
(Jeppsson 2009) prints the same. `build_bsm1` with ASM1 at BSM1's parameter values
reproduces all of them to the printed figures. These are ASM1's results with
BSM1's agreed parameters, a reference point between models, not measurements:
a difference from them says the models differ, not which is right. The
plant-wide models are
compared at 15 C (the benchmark) and at 20 C, their parameters' reference
temperature:

| tank 5 (g/m3) | NH4-N | NO2-N | NO3-N | O2 | nitrifiers |
|---|---|---|---|---|---|
| BSM1 benchmark (ASM1), 15 C | 1.73 | - | 10.42 | 0.49 | 149.8 |
| core, 15 C | 2.74 | - | 13.41 | 0.32 | 153.1 |
| nitrite level, 15 C | 15.54 | 0.27 | 6.10 | 0.66 | 65.1 AOB + 26.8 NOB |
| core, 20 C | 0.71 | - | 13.04 | 0.33 | 134.0 |
| nitrite level, 20 C | 2.39 | 0.09 | 12.99 | 0.23 | 91.7 AOB + 41.2 NOB |

The core's autotrophs are ASM2d's (growth 1.0 1/d and decay 0.15 1/d at
20 C, 0.59 and 0.087 at 15 C), against BSM1's ASM1 values at 15 C (0.5 and
0.05); its tank 5 also holds less oxygen (0.32 against 0.49). Its nitrifiers
decay more slowly with nitrate and without oxygen or nitrate (Siegrist et al.
1999), which ASM1's do not. ASM2d itself leaves 5.18 g N/m3 of ammonium and
11.05 of nitrate at 15 C (ideal clarifier): 16.2 together, as the core's 16.1,
against the benchmark's 12.1. Almost all of the 4 g N/m3 more nitrogen therefore comes
with ASM2d's equations and constants, not with the core's own processes.

The nitrite level keeps its NOB and holds nitrite below 0.3 g N/m3, as plants
at low DO do. Its nitrifiers decay at measured rates (AOB 0.17 1/d at 20 C,
0.15 at 15 C: WERF, Jones et al. 2005, Friedrich et al. 2017), three times
BSM1's ASM1 value at 15 C (0.05), and their growth slows with cooling as their
measured net growth does (Kaelin et al. 2009), AOB more than NOB. BSM1's
sludge age then nitrifies only partly at 15 C. The benchmark's 1.73 rests on
ASM1's low decay rate.

## Against ASM2d (20 C, ideal clarifier, tank 5, g/m3)

| | NH4-N | NO3-N | XH | XS | propionate | H2 |
|---|---|---|---|---|---|---|
| core, aligned | 1.611 | 11.424 | 1958.9 | 64.54 | 0 | 0 |
| ASM2d, aligned, without its positivity limiter | 1.611 | 11.424 | 1958.9 | 64.54 | - | - |
| ASM2d, aligned, with its limiter | 1.610 | 11.423 | 1958.9 | 64.53 | - | - |
| core, as shipped | 0.707 | 13.038 | 1972.8 | 62.86 | 0.006 | 0.009 |
| ASM2d, as shipped | 1.621 | 11.476 | 1958.6 | 64.53 | - | - |

*Aligned* switches off the processes the models do not share: the core's
fermentation, slower anaerobic decay, slower nitrifier decay outside aerobic
conditions and first-order hydrolysis without oxygen or nitrate, and ASM2d's fermentation. The two plants then agree to the figures
shown once ASM2d's positivity limiter is off. The limiter throttles oxygen
uptake below 1e-3 g/m3, where the anoxic tanks sit, and moves ASM2d's steady
state by 0.1%.

As shipped, the core leaves 1.6 g N/m3 more nitrate than ASM2d and 0.9 less
ammonium. Its nitrifiers decay more slowly outside aerobic conditions, so it
nitrifies more; and its own anaerobic processes (fermentation as growth, whose
hydrogen the air strips rather than the heterotrophs using it, slower anaerobic
decay and first-order hydrolysis) leave 0.6 g N/m3 more ammonium and nitrate
together. Without these the two agree.

## The nitrite level

`plantwide_nitrite` runs on the same plant, with ASM1's nitrifiers carried over
as AOB and NOB in the ratio of their yields and phosphate at a non-limiting
10 g P/m3 (BSM1's influent has none). Its results at 15 and 20 C are in the
benchmark table above. The NOB's oxygen half-saturation decides whether nitrite
accumulates: with Hiatt & Grady's (2008) 1.2 g O2/m3 the NOB wash out at 15 C
and nitrite reaches 6.2 g N/m3 at 20 C; with the apparent floc value measured on
activated sludge, 0.23 (Daebel et al. 2007), they persist (ideal clarifier; the
solver does not settle the NOB's washout with the benchmark settler). From the steady state
the plant's N, P and COD balances close over 10 days, the stripped N2 and the
oxygen taken up counted (`tests/validation/test_plantwide_nitrite_bsm1.py`).
