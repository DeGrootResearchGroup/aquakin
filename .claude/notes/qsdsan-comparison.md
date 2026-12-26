# aquakin against QSDsan: a code-to-code verification

An independent open-source simulator compared with aquakin on the published
models both implement. This is verification (is the published model implemented
as published), not validation. Neither code is taken as right: the published
model decides. No QSDsan code, equation or constant is copied into aquakin;
only results are compared.

## Plan (written 2026-12-25, before any comparison was run)

**Software.** QSDsan 1.5.5 and EXPOsan 1.5.5 (PyPI; University of
Illinois/NCSA licence) in their own virtual environment, against aquakin at
55015c8. Results cross between the two environments as JSON files.

**What both have.** ASM1, ASM2d and ADM1; the BSM1 plant (ASM1) and the
open-loop BSM2 plant (constant influent). QSDsan's phosphorus variants
(`mASM2d`, `ADM1p`, `bsm2p`) have no counterpart here and are left out.

**What is new.** `asm1` and `adm1` have no rate-by-rate check in the
repository (docs/vv_asm1.md, docs/vv_adm1.md); `asm2d` has one against a
transcription, but none against another code. BSM1 and BSM2 are already
compared with the published steady states, so there the third source says which
side departs.

**Settings.** Each model runs with one common set of constants, given to both
codes explicitly, the same start and the same influent.

| Case | Set-up | Compared | Agreement means |
|---|---|---|---|
| R1–R3 rates | asm1, asm2d, adm1; several states, switches away from 0 and 1, one near depletion | every process rate | relative difference ≤ 1e-9 (the same formula in floating point) |
| S1–S3 stoichiometry | the same models | every coefficient; COD, N, P and charge (C for adm1) closure per process, with each code's own contents | absolute difference ≤ 1e-9; closure ≤ 1e-9 |
| B1–B2 batch | asm1 (aerated) and asm2d, 1 d | every state at several times | ≤ 1e-4 of the state's range or value (integrators at 1e-8) |
| T1–T2 one tank | asm1 and asm2d, one aerated tank at steady state | every state | relative ≤ 1e-4 |
| D1 digester | adm1 alone, BSM2 digester feed, steady state | every state, pH, gas flow | relative ≤ 1e-3 |
| P1 BSM1 | open loop, constant influent, steady state | every state of the five tanks, effluent, underflow, sludge blanket | relative ≤ 1e-3, and against the published values |
| P2 BSM2 | open loop, constant influent, steady state | the same, and the digester and the streams around it | relative ≤ 1e-2 (the benchmark's own), and against the published values |

States below 1e-6 of their unit are compared absolutely. A difference beyond
the tolerance is explained only when changing the named cause in one code
closes it to the tolerance; then the published model says which side departs, or
that both are legitimate readings.

## Results (2026-12-25)

Neither code departs from a published model by more than a rounding or a named
convention in any process rate or coefficient, and every difference beyond
tolerance closes when its named cause is changed in one code. The common
constants were run twice, once at their usual values and once each moved by up
to 10 %, so two equal defaults cannot stand in for each other.

| Case | As shipped, worst | Cause | After changing the cause |
|---|---|---|---|
| R1 asm1 rates, 4 states | 4e-16 | none (EXPOsan's ASM1 table) | |
| R1 `asm1_ammonia_limitation` against QSDsan's default ASM1 | 4e-16 | none, with `KNH_H` set to `KNH_A` | |
| R2 asm2d rates, 4 states | 7e-16 | none | |
| R3 adm1 rates, 3 states | 6e-2 (acetate uptake, pH 8.54) | a, b, d, f | 1e-13 |
| S1 asm1 coefficients | 6e-3 (O2 of nitrification) | c, d | 1.4e-9 (e) |
| S2 asm2d coefficients | 1e-2 (the same) | d, and the metal molar masses | 3e-17 |
| S3 adm1 coefficients | 7.4e-5 (S_IC) | d, g | 9e-9 (nitrogen contents written to eight decimals) |
| B1 asm1 batch | 8e-4 | c, d | 2e-9 |
| B2 asm2d batch | 8e-4 | d, metals | 6e-5; 4e-10 without the positivity limiter |
| T1 asm1 tank | 8e-4 (alkalinity) | c, d | 2e-8 |
| T2 asm2d tank | 5e-4 | d, metals | 6e-15 |
| D1 digester | 4.9e-3 (gas CO2), 4.6e-3 (S_ac) | a, b, d, g, h | 6e-5 (S_ac) |
| P1 BSM1, 91 values | 7e-3 (tank 2 nitrate) | c, d | 2e-6 |
| P2 BSM2, 220 values | 45 % (reject solids), 2.8 % (tank XI) | i, j, then a, b, c, d, g, h | 8e-4 (reject alkalinity); not split further, inside the 1e-2 set beforehand |

Causes:

- **a. Carbonate ion.** aquakin's charge balance carries CO3 2-; the published
  ADM1 has bicarbonate only, as QSDsan does. aquakin departs, by design. At
  the BSM2 digester's pH it moves the pH by -0.0006 at steady state and S_ac by
  -0.11 %; at pH 8.5 the pH moves by -0.036 and acetate uptake by 6 %.
- **b. `pKa_IN` is rounded to 8.955** where its van't Hoff value, which
  aquakin's own pH solver uses, is 8.9546. The rates see 0.1 % less free
  ammonia than the pH balance does: S_ac -0.08 %. aquakin departs. Corrected in
  #1881.
- **c. 2.86 and 4.57** (aquakin, and the BSM1 report) against 20/7 and 32/7
  (QSDsan's default). Both are legitimate: the first is the printed matrix, the
  second closes COD exactly. QSDsan's BSM1 option takes the printed values.
- **d. Atomic weights**: QSDsan uses exact ones (12.011, 14.007), the published
  tables 12 and 14. Legitimate; at most 0.1 %.
- **e.** `asm1.yaml` writes 1/14 as 0.07142857 (ammonification alkalinity).
- **f. QSDsan's pH root** is found to an absolute 1e-12 in [H+], 3e-4
  relative at pH 8.5: up to 3e-5 in a rate.
- **g. Carbon contents**: from molecular formulas in QSDsan, the published
  rounded values in aquakin. Legitimate.
- **h. Water vapour pressure**: a property-library value in QSDsan (0.05629 bar)
  against the BSM2 expression (0.05567). Legitimate.
- **i. Dewatering capture**: 96.29 % in EXPOsan's BSM2 against 98 % in aquakin.
  With 98 % EXPOsan's inerts move from 1575 to 1532 g/m3, the published 1532.3,
  so EXPOsan's plant departs from the benchmark.
- **j. Internal recycle**: 60 % of tank 5's outflow in EXPOsan, against the
  benchmark's fixed 3 Q (0.7 % more flow).
- EXPOsan's BSM2 also ignores the 14.858 degC influent and runs the 15 degC
  constants, so aquakin was compared at 15 degC there.

QSDsan's default `ASM1` (not EXPOsan's plants) puts an ammonium switch on
heterotrophic growth, which the published matrix does not have.

**The digester against the published steady state.** The repository's
validation test measures S_ac 0.19 % below the published value and allows
0.5 %. Causes a and b are the whole of it: without them aquakin's S_ac is
5e-5 from the published value, and no state is further than 8e-5. QSDsan, with
the published contents and vapour pressure, is there too.

**Limits.** The published sources could not be opened in the session (their
hosts are outside its network settings), so "published" here rests on the
benchmark values and equations already transcribed in this repository's tests
and on the printed constants. BSM2 is a steady state; no dynamic influent was
compared.

The rates and matrices of `asm1` and `adm1` are kept as a test:
`tests/published/qsdsan.json`, written by `scripts/record_qsdsan.py` and compared
by `tests/unit/test_qsdsan_rates.py`. The batch, tank, digester and plant runs
were one-off scripts and are not kept. To repeat a plant run, set EXPOsan's
system up, integrate it for a day or so, then solve its own right-hand side for
the steady state with implicit Euler steps that grow: BDF to a tight tolerance
does not finish in minutes. Its algebraic units lag their recycles by one call,
so in BSM2 repeat each evaluation until it settles.
