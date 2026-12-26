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
| core, 15 C | 2.34 | - | 12.82 | 0.35 | 149.1 |
| nitrite level, 15 C | 14.31 | 0.25 | 6.06 | 0.67 | 64.6 AOB + 26.8 NOB |
| core, 20 C | 0.59 | - | 12.49 | 0.39 | 129.3 |
| nitrite level, 20 C | 1.80 | 0.08 | 12.61 | 0.25 | 89.5 AOB + 40.3 NOB |

The core's autotrophs are ASM2d's (growth 1.0 1/d and decay 0.15 1/d at
20 C, 0.59 and 0.087 at 15 C), against BSM1's ASM1 values at 15 C (0.5 and
0.05); its tank 5 also holds less oxygen (0.35 against 0.49). Its nitrifiers
decay more slowly with nitrate and without oxygen or nitrate (Siegrist et al.
1999), which ASM1's do not. ASM2d itself leaves 5.18 g N/m3 of ammonium and
11.05 of nitrate at 15 C (ideal clarifier): 16.2 together, against the core's 15.2 and
the benchmark's 12.1. ASM2d's equations and constants alone therefore leave 4 g N/m3
more than the benchmark. The core leaves 1 less than ASM2d because its inert solids
hold 0.04 g N/g COD and not 0.02: with 0.02 it left 16.1 (2.74 and 13.41).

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
| core, aligned | 1.298 | 10.898 | 1958.3 | 63.89 | 0 | 0 |
| ASM2d, aligned, without its positivity limiter | 1.298 | 10.898 | 1958.3 | 63.89 | - | - |
| ASM2d, aligned, with its limiter | 1.298 | 10.897 | 1958.3 | 63.88 | - | - |
| core, as shipped | 0.588 | 12.493 | 1973.0 | 62.05 | 0.005 | 0.008 |
| ASM2d, as shipped | 1.621 | 11.476 | 1958.6 | 64.53 | - | - |

*Aligned* switches off the processes the models do not share: the core's
fermentation, slower anaerobic decay, slower nitrifier decay outside aerobic
conditions and first-order hydrolysis without oxygen or nitrate, and ASM2d's fermentation.
It also gives ASM2d the core's nitrogen content of inert solids (0.04 g N/g COD; ASM2d's
own is 0.02). The two plants then agree to the figures
shown once ASM2d's positivity limiter is off. The limiter throttles oxygen
uptake below 1e-3 g/m3, where the anoxic tanks sit, and moves ASM2d's steady
state by 0.1%.

As shipped, the core leaves 1.0 g N/m3 more nitrate than ASM2d and 1.0 less
ammonium, so the two together are equal, which is two differences that cancel. Its nitrifiers decay more slowly outside aerobic conditions, so it
nitrifies more; and its own anaerobic processes (fermentation as growth, whose
hydrogen the air strips rather than the heterotrophs using it, slower anaerobic
decay and first-order hydrolysis) leave 0.9 g N/m3 more ammonium and nitrate
together than the aligned core. Its inert solids, which hold more nitrogen than
ASM2d's, take about as much away with the sludge.

## The nitrite level

`plantwide_nitrite` runs on the same plant, with ASM1's nitrifiers carried over
as AOB and NOB in the ratio of their yields and phosphate at a non-limiting
10 g P/m3 (BSM1's influent has none). Its results at 15 and 20 C are in the
benchmark table above. The NOB's oxygen half-saturation decides whether nitrite
accumulates: with Hiatt & Grady's (2008) 1.2 g O2/m3 the NOB wash out at 15 C
and nitrite reaches 5.0 g N/m3 at 20 C; with the apparent floc value measured on
activated sludge, 0.23 (Daebel et al. 2007), they persist (ideal clarifier; the
solver does not settle the NOB's washout with the benchmark settler). From the steady state
the plant's N, P and COD balances close over 10 days, the stripped N2 and the
oxygen taken up counted (`tests/validation/test_plantwide_nitrite_bsm1.py`).
