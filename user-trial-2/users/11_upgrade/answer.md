# Which of last year's numbers still stand?
Script: `source /opt/trial/activate && python final.py` (about 1 min; `--rerun` also reruns the studies). Working copy: `project_new/`.

| Number | Report (0.6.0) | New version, defaults | Reproduced? | Stands? |
|---|---|---|---|---|
| 01 SNH, g N/m3 | 0.468 | 1.733 | 0.4676 yes | **No** |
| 01 SNO, g N/m3 | 11.625 | 10.415 | 11.6249 yes | **No** (-10 %) |
| 01 SS, g COD/m3 | 2.391 | 0.889 | 2.3909 yes | **No** |
| 01 SALK, mol/m3 | 3.949 | 4.126 | 3.9488 yes | **No** (+4 %) |
| 02 k_bulk (at 20 C), 1/h | 0.01698 | 0.01655 | 0.01698 yes, all digits | **Yes, if stated as a fit with a prior** |
| 02 std, 1/h | 0.00106 | 0.00113 | 0.001064 (5e-5 relative off) | **Yes, same condition**; 0.00113 from the data alone |
| 03 H2O2, mol/L | 7.216e-5 | 7.305e-5 | yes | Nearly: +1.2 %, use new |
| 03 OH, mol/L | 2.778e-12 | 2.809e-12 | yes | Nearly: +1.1 %, use new |
| 03 target, mol/L | 7.60e-10 | 7.42e-10 | yes | Nearly: -2.4 %; removal 99.24 -> 99.26 %, conclusion stands |
| 03 products, mol/L | 2.364e-6 | 9.93e-8 | only as products + HO2 | **No** |
| works/steady SNH, g N/m3 | 0.287 | 0.287 (all digits) | yes | **Yes**, for its stated parameters |
| works/low_growth SNH, g N/m3 | 0.925 | 0.925 (all digits) | yes | **Yes**, for its stated parameters |

## What changed and why
**01** runs unchanged. (a) From the upgrading page: `build_bsm1()` now uses the benchmark's ASM1 parameters (muA 0.5 not 0.8, plus muH, KS, bH, ka, KX, etah, i_XB) instead of the textbook 20 C set. The report calls it a baseline against the benchmark; the published benchmark value is 1.73, so ours was wrong as a benchmark.
(b) Not on the upgrading page: the old parameters alone give SNH 0.461, not 0.468. Adding `criterion="norm"` gives all four old numbers, stopping at day 37. `help(run_to_steady_state)` says that test stops BSM1 early with ammonia too high. That this was the 0.6.0 default is my inference. So the old number was also about 1.4 % short of its own steady state.

**02** needed `units: K` on T in the model file and `pH=7.6` removed (the model never had a pH, so it never had an effect). Then it ran with another number because the prior in our model file (0.02 +/- 0.003) is no longer applied by default. `priors=aquakin.PriorConfig()` restores it, and is in the fixed script. The shift is 0.4 standard deviations. Both use an assumed noise of 0.02 mg/L and k_doc and Ea_R held fixed, so the std is not the full uncertainty.

**03** runs unchanged, only because the script takes the conditions from the model; pH is now required and is taken as the default 7.5. Why it moved: the page only lists uv_h2o2 as changed and refers to the changelog, which I did not have. The model's own summary says OH + H2O2 now forms HO2, whose dismutation returns H2O2. Switching that off (and the HO2- path) reproduces the old numbers to about 5e-6. The old "products" was 96 % HO2 from peroxide, not contaminant product; it exceeded the 1e-7 mol/L of target present by 24 times. pH 6.5-8.5 moves the target by -0.5 to +4 %.
Caveat that predates the upgrade: the script uses the model's defaults (fluence rate 1.0, scavenging 5e4 1/s, no carbonate), not "our lamp setting" as its heading says. Check before relying on table 7.

**works/** both studies read as stale because the shipped asm1 file changed; rerun, their result files are identical. The flowsheet keeps the textbook parameters (upgrading page).
Judgement for the client: they stand as calculations with that textbook set and tank5 = 1800 m3, not with the benchmark's set. With the benchmark's set in the same flowsheet (`works_benchmark_params/`): steady 0.972, low_growth 0.394 g N/m3. The scenario reverses, because its "slow" muA = 0.6 is faster than the benchmark's 0.5. The permit argument therefore rests on which parameter set suits our sludge, which this work cannot settle. Do not compare table 3's new 1.73 with 0.287: different parameters and tank volume.

## How sure
Very sure of the reproductions and of 01(a), 02, works/. Fairly sure of 01(b) (inferred from an exact match). 03's mechanism: sure of the arithmetic, not of the full list of corrections (no changelog).
