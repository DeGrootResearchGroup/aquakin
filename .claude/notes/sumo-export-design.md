# Exporting to SUMO (#1829)

2026-12-26. How SUMO stores a model, a plant, an influent and parameters, from
Dynamita's public documentation alone; what aquakin can carry over; what is built
and what is open. Nothing has been opened in SUMO.

Sources:

- **B** *The Book of SumoSlang*, SUMO26 wiki, https://wiki.dynamita.com/en/boss
- **B21** the same book for Sumo21,
  https://dynamita.com/Sumo21/The%20Book%20of%20SumoSlang.pdf
- **D** *SumoSlang for Dummies*, https://wiki.dynamita.com/en/sumoslang-for-dummies
- **U** *Updating custom code*, https://wiki.dynamita.com/en/custom_code_update
- **C** *SumoCore commands*, https://wiki.dynamita.com/en/sumocore-commands
- **M** *User Manual, chapter 2*, https://wiki.dynamita.com/en/using-sumo
- **P** the Python examples and scheduler pages,
  https://wiki.dynamita.com/en/python-examples
- **T** *Process units* and *Process models* technical reference,
  https://wiki.dynamita.com/en/process_units,
  https://wiki.dynamita.com/en/biokinetic_process_models

**Certain** means a source says or shows it. **Inferred** means the exporter relies
on a reading no source states. The tutorials' download
(`my_process_code.zip`) was not opened: it holds SUMO model files, and the issue
limits us to the description.

## How SUMO stores things

### Files and folders

| Statement | Source | |
|---|---|---|
| User code goes in `My Process Code`, laid out as `Process code`: models under `Model base`, units under `Process units`, each in a category folder | B 2, D tutorials 1-2, wiki FAQ | certain |
| A model is one Excel workbook, `.xlsx` or `.xlsm`; macros only validate it | B 2, D tutorial 2 (renamed to `.xlsx`) | certain |
| A process unit is a folder with `<folder> Group Info.xlsx`, the unit's workbook and an `.emf` picture; no special characters in names | D tutorial 1, footnote 4 | certain |
| The model's name in code is its file name | M 2.7 (`Sumo1..µNITO`) | certain |
| The GUI may want more in a model than the translator does | B 2 says it may; what, is not said | open |

### Tables and expressions

| Statement | Source | |
|---|---|---|
| A table is a descriptor row (type, name, tag), a header row and a body; it runs while the `Symbol` column and header are filled; a blank row ends it | B 3.1 | certain |
| Tables start in column B | D tutorial 1 | certain |
| Operators `+ - * / ^`, comparisons, `&&`; `;` between function arguments | B 4.1.1, 4.4 | certain |
| `If(condition; a; b)` works in a model's calculated variables | T (*SCAT, SAN*) | certain |
| `exp`, `log` by their C++ names | B 4.4 ("their C++ name"), no example | inferred |
| A very small number is added to every quotient | B 4.1.1; its size is not given | certain |
| Precedence of `^` against a sign, and of two `^` | not stated: always parenthesized | avoided |
| Whether `1/7` is an integer division | not stated: numbers are written `1.0 / 7.0` | avoided |
| Number with an exponent inside an expression | not stated: written out in full | avoided |
| Names: letters, digits, single `_ , .`; a comma reads as `_`; plain text works without subscripts | B 4.1, D tutorial 3 | certain |

### A model workbook

| Statement | Source | |
|---|---|---|
| Sheets `Parameters`, `Components`, `Calculated variables` (fixed names), `Model` | B 2.2 | certain |
| `Parameters` columns: Symbol, Name, Default, Low limit, High limit, Unit, Decimals, Rule, Principle/comment; tables tagged `Type(Kinetic)`, `Type(Stoichiometric)` | B figure 3 | certain |
| `Components` columns: Symbol, Name, Influent, Initial concentration, Primary effluent, Activated sludge, Digester, Low limit, High limit, Unit, Decimals, Phase, Particle size, Handling, SV group | U, first figure | certain |
| `Phase` L/G/S, `Particle size` S/C/X, `Handling` Integrated/Set/Algebraic/Balancing | B 5.1.1, 5.2.2 | certain |
| `SV group` may be empty | only `Energy` is shown | inferred |
| `Model`: header on row 3 with `j`, Symbol, Name, one column per component, Rate, Unit, Reaction; coefficients are numbers or expressions of parameters; an empty cell is 0 | B 6.1-6.2, D tutorial 2 | certain |
| The elemental-composition table under the matrix is for the macros' checks | D tutorial 2 calls the lower table ignored | inferred |
| No enthalpy component is needed when no unit used computes temperature | U says each library unit computes it | inferred |

### A process unit, a plant

| Statement | Source | |
|---|---|---|
| `Unit`, `Parameters`, `Code`, `Popup` sheets and their columns; a tank's code: initialization, Gujer matrix, mass balance, mapping | D tutorials 1-4 | certain |
| Code location `Dynamic` (SUMO24 on; the Sumo21 book writes `Integrated`, its tutorials `Dynamic`) | B 3.1, D | certain |
| `PAR` on the unit's `Parameters` sheet with `MODEL.PAR.Default` gives the unit its own copy, so constants are changed at the tank, not under *Models* | B figure 17 | certain |
| The library's units need quantities only SUMO's models define (`XBIO`, `kLaGCH4,bub`), so our models need their own units | D tutorials 1, 3, 4 | certain |
| A plant can be a class workbook (`Structure`: units, internal and external connections) and an instance workbook, read by `SMT<n>.exe` | B21 9.1, figures 31-32; dropped from the SUMO26 book | certain for Sumo21 |
| What the class's `Unit` sheet must hold | only its `Structure` is shown | inferred |
| A drawing can be made from such files | nothing says so | no known way |
| A `.sumo` project holds `sumoproject.dll` and a state XML | P | certain; the drawing's format is undocumented |

### Influents, parameters, running

| Statement | Source | |
|---|---|---|
| Pasted table: row 1 `time` and symbols, row 2 units (`h`, `m3/d`), then data; linear interpolation is an option | M 2.7 | certain |
| `loadtsv`: tab-separated, `Sumo__Time` in days, full names (`Sumo__Plant__Influent__param__Q`), in-code units; no interpolation unless `-interpolation linear` | C | certain |
| Constants of units by script: `set Sumo__Plant__<unit>__param__<symbol> <value>` | C, P | certain |
| A drawn unit's code name is its label without spaces and a number (`aquakininfluent1`) | the error message pictured in D tutorial 2 | inferred |

## What aquakin can carry

| aquakin | In the workbook |
|---|---|
| species, constants, matrix, rates, named expressions (written out) | yes |
| temperature correction `theta^(T - ref)` | a calculated variable per constant; the matrix keeps the raw constant, as aquakin does |
| conditions (T, a **given** pH, light) | parameters `cond_<name>` |
| `monod`, `safe_div` and the rest | written out; 0/0 is ~0 in SUMO, exactly 0 here |
| positivity limiter | calculated variables, for both directions where a rate can change sign |
| clipping of negative states | calculated variables `pos_<species>` = max(C, 0), read by the rates |
| rates per second | multiplied by 86400 |
| `auto` coefficients | as the resolved number |
| pH from the charge balance, mineral saturation, precipitation equilibrium | **refused**: solved from the state. SUMO has its own pH sheet, which is a different calculation, so exporting to it would not be a check |
| a rate function a user registered | refused by name |
| SBR phases | not the model's; a plant's phases are listed in the setup sheet, to be entered in SUMO's SBR |
| gas phase, biofilm, settlers | the setup sheet only |

Of the shipped models, 14 export; `adm1`, `wats_sewer`, `asm2d_chemp` and the four
precipitation models are refused.

## What is built

- `aquakin/utils/xlsx.py`: a workbook writer on the standard library, so no
  dependency (openpyxl is not needed).
- `aquakin/utils/sumoslang.py`, `sumo_model.py`, `sumo_units.py`: the expression
  translator, the model workbook, the three units with the plant class and
  instance.
- `aquakin/plant/sumo_sheet.py`: a plant's setup sheet and its influent tables.
- `examples/sumo/`: the hand-written ASM1, the exported one, the instructions and
  the expected answers; and BSM1's setup sheet, model and dry-weather influent.
- `tests/sumoslang_reader.py`: an independent reader written from B. It refuses
  what the table above marks "avoided". Rates and stoichiometry of the 14 models
  read back equal to aquakin's to 1e-12; both ASM1 workbooks, simulated from
  their text, give aquakin's batch and steady answers to the six figures written.

None of it is exported from `aquakin`: the interface is the owner's decision.

The reader shares our reading of the documentation, so it finds an exporter that
writes something else, never a misreading of the format. Only SUMO can find that.

## Known legitimate differences

From reading the 14 exported models line by line, and running each as a one-day batch
from its text beside aquakin.

| Difference | Size | What to do |
|---|---|---|
| **Quotients.** SUMO adds a "very small number" (size not published) to every denominator; aquakin divides exactly, and gives 0 for 0/0 in a guarded ratio | With 1e-10 or less, under 5e-7 of any rate; with 1e-6, up to 7e-4 (`asmn_n2o` 4e-3). With each species in turn at exactly zero the limits agree, `XPP / XPAO` at no biomass included | nothing, unless every model is off by the same 1e-4 |
| **Inhibition terms** `K / (K + S)` | as quotients; no other difference | |
| **Storage limits** `(Kmax - f) / (Ki + Kmax - f)` (`asm2d`, `asm2d_tud`, `asm3_biop`) have a pole in both programs just above the maximum content | none at a given state; the two solvers may step across it differently | start the stores below their maximum |
| **Negative states.** The rates read `max(C, 0)`, as aquakin does. Transport and the saved state are not clipped in either | none in the rates. SUMO's own handling of a state below its low limit is undocumented | |
| **Negative states, hand-written ASM1**: no clip, on purpose, to keep it plain | none unless a state goes negative | the instructions' batch keeps every state above 0.02 |
| **Temperature.** Corrected constants are `k * theta^(cond_T - ref)`, `theta` to 16 figures. `cond_T` is a parameter of the tank, in the model's unit (kelvin in all of them) | none | SUMO's own temperature and influent temperature do not act; set `cond_T` in each tank. An influent table with a temperature is refused |
| **pH** in `asm3_2step_n2o`, `_nhx`, `asmn_n2o`, `ozone_bromate`, `uv_h2o2` is a fixed `cond_pH` | none | SUMO's pH calculation does not act |
| **Coefficients that are expressions** are carried as such and follow a constant changed in SUMO. They use the constant uncorrected for temperature, as aquakin does | none | |
| **`auto` and numeric coefficients** are fixed numbers | none at the exported constants | export again after changing a composition |
| **Positivity limiter** (`asm2d`): which species count as reactants is fixed by the signs of the coefficients at the exported constants | none unless a changed constant flips a sign | export again |
| **Parameter limits** are aquakin's calibration bounds | SUMO may refuse a value outside them | widen them in the sheet |
| **Unit labels** of rates read `g.m-3.d-1` in every model | label only | |
| **Solver tolerance** near depletion: `SNO` in the N2O models, radicals in mol/L | relative error is large where the value is ~0 | compare absolute values there |

The clip was first left out as a legitimate difference; it is not one. In
`asm2d_tud`, when glycogen ran out the solver stepped past the pole of
`XGLY / (KGLY + XGLY)` at -0.01 g/m3: anaerobic storage ran backward and SA came out
as 0.25, 415 or 419 g/m3 by solver and tolerance, against aquakin's 63.4. With the clip
the workbook gives 63.4. The other thirteen gave aquakin's answer either way in that
batch, but for noise in species at zero.

## Limits to expect in the comparison

- SUMO's own CSTR takes an air flow and computes kLa; only our tank takes kLa.
- SUMO's default absolute tolerance suits g/m3; `ozone_bromate` and `uv_h2o2` are
  in mol/L with radicals near 1e-12, so it must be tightened.
- BSM1's clarifier: whether SUMO's layered model uses the double-exponential
  settling function and the benchmark's flux rule is not established.

## Next, after the owner's first run

1. Fix what SUMO rejects; record the answer to each "inferred" row here.
2. A mixer, a divider and a ten-layer settler as process units of our own, and
   `Structure` written from the plant's connections, would let BSM1 run in SUMO
   with the benchmark's own equations (step 4 of the issue).
