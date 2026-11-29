# The plant-wide core on BSM1

`bsm1_comparison.py` runs the plant-wide core (`../models/plantwide_core.yaml`)
and the shipped `asm2d` on BSM1 (`aquakin.plant.bsm.build_bsm1`, open loop,
the ten-layer Takács settler) with BSM1's constant dry-weather influent, and
prints tank 5 at each steady state: every figure in the tables below
(about 10 minutes).

## The benchmark

BSM1's published open-loop steady state (Alex et al. 2008), ASM1 at 15 C,
tank 5, g/m3: NH4-N 1.733, NO3-N 10.415, O2 0.491, heterotrophs 2559.3,
autotrophs 149.8, SS 0.889. `build_bsm1` with ASM1 at BSM1's parameter values
reproduces all of them to the printed figures. These are ASM1's results with
BSM1's agreed parameters, a reference point between models, not measurements:
a difference from them says the models differ, not which is right. The
plant-wide models are
compared at 15 C (the benchmark) and at 20 C, their parameters' reference
temperature:

| tank 5 (g/m3) | NH4-N | NO2-N | NO3-N | O2 | nitrifiers |
|---|---|---|---|---|---|
| BSM1 benchmark (ASM1), 15 C | 1.73 | - | 10.42 | 0.49 | 149.8 |
| core, 15 C | 3.79 | - | 10.91 | 0.39 | 125.6 |
| nitrite level, 15 C | 13.45 | 0.24 | 5.83 | 0.71 | 62.8 AOB + 26.0 NOB |
| core, 20 C | 1.07 | - | 11.22 | 0.35 | 107.9 |
| nitrite level, 20 C | 1.44 | 0.07 | 12.15 | 0.27 | 87.0 AOB + 39.3 NOB |

The core's autotrophs are ASM2d's (growth 1.0 1/d and decay 0.15 1/d at
20 C, 0.59 and 0.087 at 15 C), against BSM1's ASM1 values at 15 C (0.5 and
0.05); its tank 5 also holds less oxygen (0.39 against 0.49).

The nitrite level keeps its NOB and holds nitrite below 0.3 g N/m3, as plants
at low DO do. Its nitrifiers decay at measured rates (AOB 0.17 1/d at 20 C,
0.15 at 15 C: WERF, Jones et al. 2005, Friedrich et al. 2017), three times
BSM1's ASM1 value at 15 C (0.05), and their growth slows with cooling as their
measured net growth does (Kaelin et al. 2009), AOB more than NOB. BSM1's
sludge age then nitrifies only partly at 15 C. The benchmark's 1.73 rests on
ASM1's low decay rate.

## Against ASM2d (20 C, tank 5, g/m3)

| | NH4-N | NO3-N | XH | XS | propionate | H2 |
|---|---|---|---|---|---|---|
| core, aligned | 1.114 | 10.351 | 1957.6 | 63.36 | 0 | 0 |
| ASM2d, aligned, without its positivity limiter | 1.114 | 10.351 | 1957.6 | 63.36 | - | - |
| ASM2d, aligned, with its limiter | 1.112 | 10.362 | 1957.6 | 63.35 | - | - |
| core, as shipped | 1.066 | 11.216 | 1978.8 | 61.96 | 0.007 | 0.012 |
| ASM2d, as shipped | 1.119 | 10.425 | 1957.4 | 63.35 | - | - |

*Aligned* switches off the processes the models do not share: the core's
fermentation, slower anaerobic decay and first-order hydrolysis without oxygen
or nitrate, and ASM2d's fermentation. The two plants then agree to the figures
shown once ASM2d's positivity limiter is off. The limiter throttles oxygen
uptake below 1e-3 g/m3, where the anoxic tanks sit, and moves ASM2d's steady
state by 0.1%.

As shipped, the core leaves 0.8 g N/m3 more nitrate than ASM2d: its own
anaerobic processes (fermentation as growth, whose hydrogen the air strips
rather than the heterotrophs using it, slower anaerobic decay and first-order
hydrolysis) together account for the difference, since without them the two
agree.

## The nitrite level

`plantwide_nitrite` runs on the same plant, with ASM1's nitrifiers carried over
as AOB and NOB in the ratio of their yields and phosphate at a non-limiting
10 g P/m3 (BSM1's influent has none). Its results at 15 and 20 C are in the
benchmark table above. The NOB's oxygen half-saturation decides whether nitrite
accumulates: with Hiatt & Grady's (2008) 1.2 g O2/m3 the NOB wash out at 15 C
and nitrite reaches 3.2 g N/m3 at 20 C; with the apparent floc value measured on
activated sludge, 0.23 (Daebel et al. 2007), they persist. From the steady state
the plant's N, P and COD balances close over 10 days, the stripped N2 and the
oxygen taken up counted (`tests/validation/test_plantwide_nitrite_bsm1.py`).
