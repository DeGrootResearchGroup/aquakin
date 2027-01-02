# Checking a result independently (#2136): list, measurements and design

1 January 2027, on `main` at 28cee64. **Decided: the owner agreed to all six recommendations on
1 January 2027.** Pull request 1 (steady states) is built; the rest is not. The evidence is in the tables after the decisions.

## In short

- Every "converged" in the library today comes from the search that found the answer. The one separate confirmation, a run in time
  when a steady state has lost an organism, gives a warning and leaves the flag as it is.
- I tried simple checks on the unfixed code of ten faults that gave a wrong answer without a word.
  **The checks that could always run catch eight. The check on request catches one more. One gets past both.**
- On 104 fits, 228 designs and 136 steady states that the library calls converged, they made **no false alarm** once two
  faults of my own prototype were corrected (building and reviewing it found four more kinds, see "As built"). They did flag 6, and each flag was true. The two design checks that work from
  plain solves (the value, and what each sample adds) were only tried on the replays, so their false alarms are not known yet.
- For a steady state the check costs 0.01 s. For a fit of 3 parameters to a plant it costs about as much as one more
  gradient, of which a fit takes many.
- **The limit:** the checks use the same model equations as the answer. They cannot see a wrong equation, a wrong
  parameter value, or a figure added up wrongly afterwards. The sludge age of #2168 (1.97 d for 7.08 d) passed everything.

## What would run always

| Result | What is checked | Extra time |
|---|---|---|
| Steady state | Would a small disturbance grow, counting every organism the start held, however little is left? How far is the state from rest, as a part of itself? | 0.008 s on BSM1, 0.015 s on BSM2 |
| Fit | Does a 1 % move of any parameter improve it? Does the data respond to each parameter? Is the gradient at the start that of the solve? With a given `sigma`, is the misfit anywhere near it? | 2 solves per parameter, and 6 more |
| Design | Work out its value again from plain solves. Does every sample add information? Would moving one sample, or a concentration, help? Is the gradient at the start right? | 2 solves per parameter and a few more: 1.8 s beside a search of 10 s, 0.03 s when repeated |
| Posterior draws | Do the chains agree (`r_hat`, effective draws)? Both are worked out today, but nothing is said. | none |

"Plain solves" matters: the check of a fit or a design uses no derivative from the library, so a wrong derivative cannot hide from it.

## What would run on request: `verify`

It solves again in ways that should not change the answer, and says where the answers disagree.

| Asked about | What it does | BSM1 | BSM2 |
|---|---|---|---|
| A steady state | The checks above; the search from a start moved 1 %; then 50 days in time from the answer, moved 1 % and with a little of each lost organism put back | 35 s the first time, 0.1 s after | 124 s, then 0.3 s |
| A solve | Again with a tolerance 100 times tighter | 35 s the first time, 22 s after (the solve itself: 26 s, then 5.5 s) | 55 s, then 4.7 s (the solve itself: 99 s, then 1.1 s) |
| A gradient | Against differences of the solve, with two step sizes | 22 s (the gradient itself: 109 s, then 67 s) | 62 s (the gradient itself: 315 s, then 188 s) |
| A fit | The checks above, and the fit again from two moved starts | about 2 more fits (not run) | |

The BSM1 solve and gradient are over 7 days of dry weather, the BSM2 ones over 2 days of a daily flow wave. Most of each
first time is compilation.

## What the user types and sees

The numbers are measured. The wording was the proposal; what is built differs in detail.

**1. A real past bug (#2271), on its unfixed code.** A BSM1 sweep washes the nitrifiers out, then returns to normal conditions.
`converged` was `True`, with ammonia at 40 g N/m³.

```
>>> ss = plant.steady_state(y0=last.state)
CheckWarning: this steady state failed a check: a small disturbance grows by 11 % per day,
mostly XB_A in tank5. The start held XB_A, and the plant would not stay here.
>>> ss.converged
False
>>> print(ss.check)
failed
  failed  stays put     a disturbance grows 0.109 per day (XB_A in tank5, tank4, tank3)
  ok      at rest       within 1e-13 of itself
```

Asked for more:

```
>>> print(aquakin.verify(plant.steady_state, y0=last.state))
failed: the answers disagree
  tank5.SNH   40.0 as returned    2.23 after 60 days in time with 1 % of the lost XB_A put back
```

**2. A gradient (#2141, still open).** A thickener passes its target solids during the run.

```
>>> print(aquakin.verify(jax.grad(loss), params, of=loss))
failed: the gradient is not that of the solve
  asm1.bH     0.0935 as returned    -3.07 by differences (-3.069 and -3.070 with two step sizes)
```

**3. Nothing wrong.** BSM1, 7 days of dry weather:

```
$ aquakin study verify studies/dry-week
ok
  solved again 100 times tighter: no state moved by more than 3 parts in a million of its peak
```

In the editor, a result's line "The fit converged after 12 iterations" gains one word, **ok**, **suspect** or **failed**, with the
reasons under it, and a **Verify** button that says it takes minutes. The assistant reads the same words, since it reads the study's files.

## How it tells a disagreement from round-off

- **Solver error shrinks when the tolerance does; a real disagreement does not.** On BSM1 the largest change, as a part of each
  state's peak, was 2.7e-6 at the default tolerance and 1.8e-7 at 100 times tighter, both against 1000 times tighter (BSM2: 5.0e-6 and 9.0e-8).
  A start moved by 1e-12 changed it by 2e-9. Real disagreements above were 20 % or more.
- **A derivative is compared with two step sizes.** It is right if either agrees within 5 %. It is wrong if the two agree with
  each other and not with it. **If the two also disagree with each other, the answer is "could not tell"**, which names the two
  numbers and does not change `converged`. That happened for 2 of 228 designs, both started where the samples say almost nothing.
- **A flat start is not judged.** Where the loss hardly changes, its slope is only noise.
- **Steps stay inside the bounds.** My first prototype stepped over them, and that alone gave all its false alarms on gradients.

## The owner's decisions (1 January 2027)

1. **`converged` is `True` only if the search finished and no check failed.** "Suspect" leaves it `True` and warns. This
   holds for `criterion="norm"` too. Existing scripts read `converged`, and they are the ones to protect.
2. **The cheap checks always run**, for plant fits too, with `check=False` to skip them. These wrong answers look like right
   ones, so nobody would think to ask.
3. **Failed**: a disturbance that grows by more than 0.1 % per day, a state more than 1 % from rest, a small move that
   improves a fit or a design, a wrong gradient, data that do not respond, or a sample that adds nothing. **Suspect**: a misfit
   more than 10 times what `sigma` allows (#2333), since a poor model also gives that, and chains that do not agree
   (`r_hat` above 1.01). The `r_hat` limit is measured before it is built.
4. **The check on request is `aquakin.verify(plant.steady_state, y0=warm)`**, the same call handed to `verify`, with
   `aquakin study verify` and a button in the editor. (`plant.check()` and `aquakin study check` mean other things, and
   `result.verify()` would make every result keep its model and data.)
5. **Fits and studies save a `check:` block** (the word and the reasons). Older files without it read as "not checked";
   nothing old is rewritten or judged again. A study whose steady state failed stops with an error, as one that did not
   converge does; a suspect one is saved with a warning.
6. **Steady states come first**, then fits and designs.

On 2 January 2027, from the measurements of pull request 2 (below):

7. **The misfit limit stays at 10.** It makes one shipped fit suspect, which stays converged; its test is unchanged.
8. **`check` is in `NOT_SAVED` of `test_calibration_save.py`** until pull request 5 saves it.

## How it splits into pull requests

Each is useful alone. Numbers in brackets are the issue's steps.

1. The three words, the report and its warning, for `Plant.steady_state`, `run_to_steady_state` and the reactors' steady states (5).
   With it, the test that lists every public result with a success flag and refuses a new one without a check (6); the results
   not yet covered are on a list that can only get shorter.
2. Fits, reactor and plant through one function (3). It also finishes #2333 and steps 1 and 2 of #2109.
3. Designs (4).
4. Posterior draws (step 3 of #2109).
5. The `check:` block in saved fits and studies, and the word in the editor. It takes `check` out of `NOT_SAVED` in
   `tests/integration/test_calibration_save.py` again.
6. `verify` for a solve and a gradient, then 7. for a steady state and a fit (7).
8. `aquakin study verify` and the editor's button (7).
9. The weekly run on random plants (8), after the random flowsheets of #2135 step 4.

### As built: pull request 1

- **A growth counts only if every state close by shows it.** With BSM1's published steady state and the `takacs` settling flux,
  several layers hold the same solids, the flux between them switches there, and the Jacobian shows growths of up to
  730 per day that the plant does not have: a disturbance followed in time swells about threefold and stops. At states 1e-4 away,
  45 to 65 % show the true picture (every disturbance dies out, the slowest at 0.117 per day). So 20 such states
  are looked at, and if one of them is stable the finding is "could not tell". The census above had missed this: it held no
  plant with that flux. Comparing the rates on two sides of the state, the first version, was not enough.
- **Switches are settled one by one.** The review found the same false alarm with six such settlers: each switches on its own, so
  only about 1 in 30 states close by is on the right side of all six, and 20 draws can miss it. Now only what takes part
  in the fastest growing mode is drawn again, and a draw is kept if it grows less. It fails after 20 draws in a row that do
  not help, so a washout, which is there on both sides, still does.
- **"1 % from rest" looks 1000 days ahead**, the time scale of the growth limit (0.1 % per day). The review found a full storage tank
  failing at the default settings, in 16 of 18 set-ups: its inflow fades as it fills, so what it holds makes for
  a composition 56 % away that it never reaches; in 10,000 days it moves by less than 1e-6. The step to rest is
  therefore `(1 / 1000 d - J)^-1 F`: the Newton step for what is faster, and the rate times 1000 days for what is slower.
  So at the default tolerance (1e-6 per day) this finding can only fail a state through a loose test, and "stays put" does the work.
- **What is on its way to zero is measured against all the start held**, not a thousandth of it: nitrifiers that do wash
  out, down to 0.002 of 150 g/m³, were 1.3 % from rest otherwise. Anything else stays measured against itself.
- **The search hands over its Jacobian**, so a repeat call stays as fast. `run_to_steady_state` has none and compiles one.
- **A washed-out organism gives one message.** If the check fails, its warning names the organism and no forward run is made.
  If the state passes, the forward run is made as before, and what it finds makes the check "suspect".
- **Time**, `main` against the branch on one core each, first call then repeats: `steady_state` on BSM1 21.4, 0.070 against
  21.7, 0.078 s, and on BSM2 93.7, 0.126 against 88.3, 0.133 s; `run_to_steady_state` on BSM1 52.3, 20.2 against
  54.5, 22.3 s, and on BSM2 204, 80 against 245, 83 s. Every state is bit-identical. A repeat solve does the same work as
  `main`'s and then the check, 8 ms on BSM2.
- A lost organism is the third finding, "reached". #2041 (0.95 % from rest) stays a miss of the 1 % limit.

### As built: pull request 2

Fits, in `calibration/fit_check.py`, one function for `calibrate`, `Plant.calibrate` and `fit`. What differs from the design, and why:

- **Solves.** 2 for each fitted quantity and 2 more, up to four at once (the same bits); 2 to 6 more where the gradient does
  not agree at the first step. The start and the answer are free: the objective remembers them from the search. For
  L-BFGS-B each solve carries a gradient, since a program without it took 21 s to compile on BSM1 and saved 2.7 s a solve.
- **Time.** Three constants of BSM1, a fit of 7 iterations: 129 to 134 s on `main`, 125 s here, 12 s of it the check. The first
  version took 56 s for the check. A reactor: 10 s, 0.1 s of it the check. The fitted numbers are bit-identical.
- **The slope is measured along a step of every coordinate at once**, not along the gradient: an error in a small entry hid.
- **Two measures of the slope must agree with each other**, by parts of themselves. Judged by parts of what the gradient
  claims, they failed six right fits of exact data with an estimated noise, started at the answer.
- **A flat answer** is "failed" only where the start was as good. Otherwise the data led there, which can be right (a rate so
  fast that all is gone by the first sample), and it is "could not tell".
- **Right fits tried:** 1,023 checked, on a closed-form decay and on real solves (asm1, steps and pulses in a feed, a threshold, a
  cap, a fraction in log-odds, an SBR). None failed. 6 failed, all wrong; 33 were suspect, 17 wrong and 16 with bounds that
  exclude the true value. L-BFGS-B called one of the 6 converged with its rate 24 % off.

**The misfit of every shipped fit that gives a `sigma`**, per degree of freedom (#2333, step 1):

| Fit | Misfit |
|---|---|
| WATS sewer, book Fig. 3.11: `sigma` is the accuracy of reading a printed chart | 34.4 |
| ASM3+BioP, Delft and Haarlem, anaerobic phase | 6.6 |
| ASMN N2O, Pocquet batch | 3.2 |
| `experiment_design.md`, the wrong one of two models compared | 3.1 |
| ASM2d-TUD, Smolders and Kuba data (5 fits) | 0.7 to 2.8 |
| ASM3+BioP, Rieger; ASM3, Koch (2 fits) | 2.6; 0.1 and 1.6 |
| the two examples, the README and the other documentation pages | 0.4 to 1.2 |
| for comparison, the 29 wrong fits of #2333 | 155 to 216 |

Those 29 have a `sigma` of 2.5 % of the signal. At 10 % they would read about 10 to 14 (by arithmetic), so a higher limit
would miss them.

## Evidence

### 1. What each flag rests on today

| Public result | Its flag | What it rests on |
|---|---|---|
| `calibrate`, `Plant.calibrate` | `converged` | SciPy's stopping test. Two exceptions: a fit that gained nothing must be at a minimum (#2323), and one whose data respond to nothing is not converged (#2223) |
| `fit` | `converged` | SciPy's stopping test alone |
| `profile_likelihood`, reactor and plant | none of its own | Each grid point's fit has its flag. An interval is reported whatever they say, apart from the handling of a cut interval |
| `sample_posterior` | none | `r_hat` and `ess_bulk` are in the result; nothing warns |
| `optimize_experiment`, `optimize_discrimination` | `success` | SLSQP's stopping test, repeated from moved samples until nothing better is found, all with the library's own criterion and gradient |
| `optimize_design` | `success`, `feasible` | SciPy's stopping test; `feasible` is worked out again from the constraints |
| `Plant.steady_state` | `converged` | Residual, one Newton step and a stability test, by the search that found it. A lost organism also starts a run in time (`WashedOutWarning`), which changes no flag |
| `run_to_steady_state` | `converged` | The residual at the end of the run. No stability test |
| `BiofilmReactor.steady_state`, `DispersedFlowReactor.steady_state` | `converged` | As `Plant.steady_state`, without the run in time |
| `steady_state_dgsm` | `converged` for each sample | The steady state's own flag |
| `identifiable_functions` | `complete` | A proof; the lists are empty without one |
| `fisher_information`, sensitivities, gradients, every solve | none | An error if the solver stops; nothing says that a number is wrong |
| Studies | the library's flag, copied | `fit.yaml` and `design.yaml` store `converged`; a steady study that did not converge stops with an error |
| The editor | "converged" or "did not converge" | The word in those files |
| The assistant's tools | none of their own | The study's files, or what a script prints |

The list is from reading the code.

### 2. Past bugs on their unfixed code

"Always" is the cheap check, "request" the further solves. A dash means not needed, so not run.

| Bug | Code | What the library said | The check's finding | Always | Request |
|---|---|---|---|---|---|
| #1471 washout of a chemostat | a88675f8 | X = 0 for 48.3, converged | a disturbance grows 1.3 per day, in g/m³ and in kg/m³ | caught | – |
| #1583 BSM1 from 1 % of the biomass | d790bd51 | ammonia 39.97 for 1.73, converged | grows 0.109 per day, XB_A | caught | – |
| #2016 a clock in seconds | b0cd24e2 | S = 12.0, 10.8, 7.2 and 21.4 for 6.67, all converged | 72, 55, 8 and 128 % from rest | caught, all 4 | – |
| #2271 a sweep that stays washed out | a05f5ca6 | ammonia 39.97, converged | grows 0.109 per day, XB_A | caught | caught: 2.23 after 60 days |
| #2026 a fit of a large constant | ef4fe06 | the start, converged after 0 iterations | a 1 % move lowers the loss by 3 % | caught | – |
| #2333 a wrong minimum | not fixed | see below | a small move **misses** it; the misfit shows it | caught, only with a given `sigma` | – |
| #2134 a design's useless sample | 4a343849 | 7.27 for 12.70, success | the sample at time 0 adds nothing (share 0.0). Moving one sample gains only 0.22, so that alone points the wrong way | caught | – |
| #2336 at its first version | 1b062f74 | log det -1.105 for 2.753, success | a move of 1 % of the range gives 2.757 | caught | – |
| #2159 an absent organism | not fixed | information 7.0e14 | 110.2 by differences, with both step sizes | **missed**: `fisher_information` has no flag to check | caught, 4.5 s |
| #2168 sludge age | 29f49e8 | 1.967 d for 7.084 d | 1.967 d with a tighter tolerance and with a moved start | **missed** | **missed** |

Three more, beyond the ten counted above:

| Bug | What was found | Always | Request |
|---|---|---|---|
| #2097 a feed that changes late (2beab0f1) | slope -0.0164 claimed, -0.0137 by differences | would be caught in a fit, by the gradient at the start | caught |
| #2141 a thickener at its target (not fixed) | +0.094 claimed, -3.07 by differences | as above | caught |
| #2041 an SBR frozen in its first phase (not fixed) | 0.95 % from rest, just under the limit of 1 % | **missed** | caught: it does not stay there when run on for 3 days |

For #2333 I made 240 fits of `a exp(-b t)` with SciPy's least squares, started 10 and 100 times too high. 29 ended wrong and "converged".
A small move caught none. A parameter that no longer changes the loss caught 20. The misfit caught all 29 (at least 10 times what `sigma`
allows). Without a given `sigma`, 9 would get through.

**A case that looked like a miss and is not.** BSM2 on `main`, from 1 % of its warm start, gives ammonia 40.0 (the
published value is 0.16), converged, and the check passes it. It is a real second steady state: the digester has soured (pH 4.94) and no
nitrifiers are left. With 1 % of the healthy plant's lost organisms put back, it returns to 40.0 and they die out again over 400 days. The library
already warns that the digester has failed. A check of this kind says whether a plant would stay at a state, not whether it is the one you want.

### 3. False alarms

The prototype ran after every fit, design and steady state of a sample of the tests, and of five shipped examples
(`ozone_demand_design`, `bsm1_dry_weather`, `sensitivity_demo`, `ifas_vs_cstr`, `bsm2_mass_balance`).

| | Called converged | Flagged by the final rules | Could not tell |
|---|---|---|---|
| Fits | 104, from 87 tests and examples | 2, by the misfit: both have their right answer outside the bounds | 0 |
| Designs | 228, from 19 | 0 | 2 |
| Steady states | 136, from about 60 | 4, by the distance from rest: each was asked for with a loose test (`tol=1.0`, `tol=1e-6` per second, `criterion="norm"`) | 0 |

- **This table was too kind.** Building the check and its review found four more kinds of false alarm among steady states: BSM1 with the `takacs`
  flux, an organism that truly washes out, a full storage tank, and several settlers. The sample held none of them (see
  "As built" above). The review tried about 280 steady states at the default tolerance, and found the last two.
- **The first version of the prototype did give false alarms**, from two faults that the real code has to avoid. It stepped over the
  bounds (8 fits, and most of the designs started at the end of their window). It also measured a substance that is washing out
  against the little that is left of it (11 steady states), not against what the start held. I ran the cases again after
  correcting both, and none was flagged; the numbers above are for the corrected rules.
- `criterion="norm"` of `run_to_steady_state` stops, with its default settings, while substances that leave the tank are still falling.
  That is how it is documented, but its `converged` would become `False`.
- The fits' checks here used the fit's own compiled loss, and the designs' (a small move, and the gradient at the start) the search's
  own criterion. Only the replays used plain solves. Pull request 3 has to measure the false alarms of each sample's share first.
- The sample was stopped before the end of the test files. Three tests failed in it, all because they compare the file that a
  warning names and my plugin stood in between. The validation fits are thinly covered (6), so the limit on the misfit needs the
  wider measurement that #2333 asks for.

### 4. Cost

One core for each run, with other runs on the other cores, so a little slower than alone. First call, then a repeat, in seconds.

| | BSM1 (145 states) | BSM2 (188 states) |
|---|---|---|
| `steady_state` | 17.7, 0.05 | 77.5, 0.10 |
| Always: its check, with the Jacobian the search already has | 0.008 | 0.015 |
| The same with a Jacobian compiled for it | 3.4 more, once | 18.3 more, once |
| The search from a start moved 1 % | 0.1, 0.05 | 0.1, 0.09 |
| 50 days in time from the answer moved 1 % | 34.4, 0.07 | 124.1, 0.24 |
| ... which comes back to within | 3e-6 | 4e-4 |
| A solve at the default tolerance (7 d of dry weather; 2 d of a daily wave) | 26.0, 5.53 | 99.1, 1.11 |
| ... 10 times tighter | 24.1, 11.0 | 49.3, 2.06 |
| ... 100 times tighter | 35.0, 22.1 | 55.3, 4.68 |
| ... 1000 times tighter | 59.1, 46.4 | 61.0, 8.17 |
| A reverse gradient of that solve | 108.8, 67.0 | 314.9, 187.6 |
| ... checked by differences, four solves | 22.3 | 61.9 |

The cost of a plant fit's check (2 solves per parameter and 6 more) is worked out from these, not run.

### 5. The scripts (in a scratch folder, not committed)

- `chk.py`: the checks. Steady: the eigenvalues of the full Jacobian by NumPy, and the Newton step over the size of each state (or a
  thousandth of what the start held). Fit: the loss 1 % either side of each parameter, and the slope at the start against differences.
  Design: log det of the information from differences of plain solves, each sample's share of it, and the best move of one sample.
- One script for each bug, with `PYTHONPATH` set to a worktree of the unfixed commit. Each builds the case of its issue.
- `chkplug.py`: a pytest plugin that wraps `_fit_result`, `_slsqp_design` and the plant's two steady states, and writes one line for
  each result.
- `cost.py`: the timings, on one core.
