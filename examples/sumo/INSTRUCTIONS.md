# Checking aquakin's ASM1 in SUMO

One completely mixed, aerated tank, in two models: `asm1_by_hand` (typed from
Henze et al. 1987) and `asm1_exported` (written by aquakin). Both should give the
numbers below. Nothing here has been opened in SUMO yet: the files follow the
public format description, so a build error is a useful result.

## Set up

1. In SUMO, open *View > Directories > My process code*. Copy the contents of
   `My Process Code` (here) into that folder, keeping the subfolders. If your
   folders are spelled differently (`Process Units`), use yours.
2. Restart SUMO. Under *My Process Unit Category*, place `aquakin influent`,
   `aquakin tank` and `aquakin effluent`, and join them in that order. SUMO's own
   influent, tank and effluent will not build with these models.
3. In the model step, choose *Advanced*, then *My Model Category*, then
   `asm1_by_hand`. Build.

**If it does not build**, copy the message: it names the unit, worksheet and row
(`[.../Code row 11]: Variable ... not found`). Send it, and the SUMO version.

## Run

| | Case 1: steady tank | Case 2: batch test |
|---|---|---|
| Influent `Q` | 1000 m3/d (as set) | **0** |
| Tank | 5000 m3, `kLa` 240 1/d, `SO_sat` 8, 20 °C (all as set) | the same |
| Start | anything | the initial concentrations (a fresh build, or *Reset*) |
| Run | *Steady-state* | *Dynamic*, stop time 1 day, data interval 1 h |

Then choose `asm1_exported` as the model, build, and run both cases again.

## Expected answers

g/m3, alkalinity (SALK) in mol/m3. All components are in `expected_steady.csv` and
`expected_batch.csv`.

| | SS | XS | XB_H | XB_A | SO | SNO | SNH | SALK |
|---|---|---|---|---|---|---|---|---|
| Steady | 2.922 | 1.453 | 95.26 | 7.602 | 7.705 | 38.34 | 0.4897 | 2.042 |
| Batch, 0 h | 60 | 200 | 500 | 100 | 2 | 5 | 50 | 10 |
| Batch, 1 h | 10.45 | 158.5 | 555.9 | 102.1 | 1.312 | 12.90 | 35.80 | 8.421 |
| Batch, 3 h | 6.985 | 70.45 | 605.9 | 106.9 | 1.578 | 33.38 | 10.53 | 5.154 |
| Batch, 24 h | 1.396 | 3.930 | 534.4 | 106.6 | 7.413 | 50.41 | 0.0285 | 3.187 |

## Reading the result

A match is three significant figures. These differences are legitimate:

- the third or fourth figure, or a value near zero (SNH after 6 h): SUMO's solver
  tolerance. Tighten it and the gap should shrink;
- batch values at 4 h, where ammonia runs out and everything changes fast;
- a concentration that goes negative (none should here): `asm1_exported` reads it as
  zero in the rates, as aquakin does, and `asm1_by_hand` does not.

Set the temperature at the tank (`cond_T`, in kelvin), for `asm1_exported` only: SUMO's
own temperature does not reach these models, and `asm1_by_hand` is at 20 °C.

| What you see | What it means |
|---|---|
| Neither model builds, with the same message | aquakin misread the format: send the message |
| `asm1_by_hand` builds and matches, `asm1_exported` does not | a fault in the exporter |
| The two models agree with each other but not with the table | units, the tank's code or its settings: check `Q`, the volume, `kLa`, and that the batch began at the 0 h row |
| Only SO differs | `kLa` or `SO_sat` |
| Steady matches, batch does not | the starting concentrations |
| SI is not 30, or XI not 51.2 (steady) | the transport terms, not the kinetics: they do not react |

## Optional

- **No drawing needed:** SUMO's translator (`SMT<n>.exe`, in the Sumo21 guide) reads
  the plant from files:
  `SMT<n>.exe "<...>\My Process Code\Plant instances\asm1_by_hand test.xlsx" out.xml -addpath "<...>\Process code"`.
  It checks the files' syntax only.
- **SUMO26** ships an MCP server, so an AI assistant on the same computer can run
  the cases and read the results from a saved, built project.

`python make_asm1_kit.py` rewrites the files above. `bsm1/` (written by
`make_bsm1_sheet.py`) is the next step, once this check passes: the setup sheet, model
and dry-weather influent of BSM1.
