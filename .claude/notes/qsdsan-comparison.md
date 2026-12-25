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
