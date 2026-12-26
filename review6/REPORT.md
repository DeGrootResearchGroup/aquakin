# Correctness review round 6: plants

Base: `claude/amazing-einstein-wqv49j` at 70198d72 (main plus nearly all open pull requests), 26 December 2026.

How a finding got in: a script reproduces it on the base, and the right answer was worked out by another route.
A second agent then tried to refute it by a different method. Exceptions, checked by one reviewer plus a rerun or a
reading of the code by the coordinating agent: 15, 16, 22, 28 and the three faults of #1964.
That a fault is also in 0.6.0 was found by running 0.6.0, except for 7, 13, 22, the items of #2014 and the ion signs,
where the 0.6.0 code was read. Mind also that the edits in 21 were first promised to work after 0.6.0.
"Owner" means the fix needs the owner's decision.

## A. Regressions since 0.6.0

| | What a user does | Gets | Right | Issue | Owner |
|---|---|---|---|---|---|
| 1 | Recirculates an MBR's sludge at more than the plant's feed | `WiringError` "no outlet" | the flows 0.6.0 gives | #2047 | no |
| 2 | Profiles a switch time, sigma estimated, two or more channels | `ValueError` after the whole sweep | an interval, 6.97 to 7.08 | #2072 | no |
| 3 | Joins two digesters in an adm1 mixer before `ADM1toASM1` | reject at 35 °C, silent | the feed's 15 °C | #2037 | no |
| 4 | Edits `plant.units["tank_aeration"].setpoint` | edit undone, silent | DO 1.0, as 0.6.0 | #2048 | yes |
| 5 | `StorageTank(empty_fraction=0)` | volume -10 m3, silent | 0 or more | #2039 | no |
| 6 | IFAS, thick film of 2 to 4 layers, oxygen setpoint, no film seed | `converged=False` | true: that film has no steady state; 0.6.0 started thinner and had one | #2075 | cap only |

## B. Silent wrong answers, also in 0.6.0

Most serious first.

| | What a user does | Gets | Right | Issue | Owner |
|---|---|---|---|---|---|
| 7 | Runs `adm1` in a CSTR, MBR or SBR (1000 m3) | 905 kg CH4/d | 268 | #2012 | yes |
| 8 | Feedback dose as in `DosingUnit`'s docstring | dose 0, N = 20 | 3.30 m3/d, N = 5 | #2049 | warning only |
| 9 | Limit (maximum, percentile, time above) on a stream that flows part of the time | SBR TSS maximum 2211, exceeded; bypass at 100 on 2 days in 10, p70 of daily means 0, met | 0.1, met; 100, exceeded | new | yes |
| 10 | `set_temperature` or a zone edit on an `ActivatedSludgeTank`, then saves | reopened SNH 11.5 | 18.0 | #2040 | partly |
| 11 | Digested sludge through an adm1 mixer before `ADM1toASM1` | reject alkalinity 93.8 | 102.3 | #2037 | no |
| 12 | Alkaline sludge through `ASM1toADM1` (strong ions have the wrong sign, as in BSM2) | digester pH 7.11 | about 7.43 | #2038 | yes |
| 13 | Sludge age of an SBR followed by a fixed tank | 0.29 d | 4.70 d | #2013 | yes |
| 14 | Reverse-mode gradient when wastage starts late | -721; 0 for a storage tank | -3027; -4071 | #2050 | no |
| 15 | Sludge age with reactors of two models | 18.3 d | 15.5 d | #1915 | no |
| 16 | Carbon footprint of a plant that strips N2O | 42.7 kg CO2e/d, N2O shown as 0 | 56.1 | #2062 | yes |
| 17 | Primary sludge pump on and off | 48 % of solids vanish while off | none | #2042 | yes |
| 18 | `steady_state()` with an SBR | converged, effluent flow 0 | 800 m3/d on average | #2041 | yes |
| 19 | SBR behind another unit, undersized | 2590 m3 in a 1000 m3 tank | a warning | #2041 | yes |
| 20 | Saved statistics of an SBR run (`statistics.yaml`, `stats=True`) | hourly saves 40 kg/d, 15 min 130 | 160 | new, belongs with #1937 | yes |
| 21 | Edits `feed_layer` or `tss_factors` of a `TakacsClarifier` | TSS 12.5 | 9.4 | #2040 | no |
| 22 | Sets `settling_params` after a solve on an hourly plant | velocities divided by 24 | as given | #2060 | no |
| 23 | Heat balance with a storage tank nearly empty | 290.0 K | 297.1 K | #2042 | BSM2 figures |
| 24 | Derivative of a storage tank that fills | -6.67 and 0 | 0 and 0.9 | #2073 | yes |
| 25 | `steady_state()` with a full storage tank | 53.9 m3 in a 50 m3 tank | 45 | #2073 | yes |
| 26 | `to_csv(unit="clarifier")`, or a delay or chlorine tank | layers headed "SI", "SS"; a load headed g/m3 | state names, or a refusal | new | new refusals |
| 27 | Water bypassing a UV unit mixed back | 15.8 organisms | 100 014 | new | warning, new option |
| 28 | Solids in a film whose biomass is held fixed grow without limit | 457 kg COD/m3 at 1000 d | a message | #2075 | yes |
| 29 | `step()` on a measured state that crosses its level once | dA/dk -4.90 | -7.04 | #2074 | warning |
| 30 | Forward sensitivity of an SBR that is nearly idle | phases stepped over | landed on | #2074 | no |

Smaller silent ones: parallel trains, bypass BOD, a thickener in the sludge age and `storage_report` (#2014);
SBR averages when sludge breaks through (#2041); edits of an interface's `T_op` and pKa (#2038);
a patterned flow that goes negative (#2035); `adjoint_trajectory` by a switch time (#2074).

## C. Loud failures, also in 0.6.0 except where said

- `steady_state_sensitivity` is NaN if any state is held; shipped BSM2 with `RejectStorage()` included (#2074).
- `evaluate(indices=True)` raises `KeyError` on `asm2d_tud` and `asmn_n2o` (#2014).
- An IFAS with an oxygen setpoint fails in the default solve from 50 states up (#1921 item 5).
- A study table over an influent with named constants is refused (#2034; constants are newer than 0.6.0).

## D. The suspicions of #1921

| Item | Result |
|---|---|
| 1. Reset past another event's threshold | Real: it does not fire. Undocumented rather than wrong. |
| 2. Saturated recycle pump taken as constant | Did not reproduce; signal-driven pumps are never taken as constant. |
| 3. `optimize_discrimination` | Not plants; not looked at here. |
| 4. `step()` on a measured state | Real, and wider: every derivative (29). |
| 5. IFAS with an oxygen setpoint | Still fails. |
| 6. `evaluate` with a unit without a model | Works now; 0.6.0 failed. |
| 7. NaN for a frozen film | Real, and wider (C). |

## E. 0.6.0 against the base

Compared to 1e-4, every difference traced to a changelog fragment: 34 small and medium plants, BSM1 (1 day open loop,
half a day closed loop), BSM2 (steady state and 7 dry-weather days), six pages of the 0.6.0 docs, 22 saved flowsheets,
result folders and studies, fits, Fisher, profile, ranking, and nine event cases.
BSM2 over 7 days: EQI 5446.91 to 5447.04, OCI 9198.5 to 9196.9, biogas flow at most +0.7 % (#1465, #1881).
The comparison itself found no regression; those in A came from the area reviews.

## F. Plant.compile (#1964), merged onto the base

No compared number changed. Three silent faults of its own, only for classes a user wrote. One merge conflict (#1998)
and one break git does not report (#1999).

## G. Not covered

- `sample_posterior` on 0.6.0 against the base.
- Profile, Fisher, ranking and posterior studies on an SBR.
- Mass balance with events beyond the cases run by hand; heat balance on disinfection units.
- Seconds clocks on a compiled plant.
- The search for code written for one kind of unit was by reading; only suspicious places were run.
- Units of measure were left to #1985.

## I. Found after this report was first written

- Reverse-mode gradients wrong by orders of magnitude when an input changes gradually and late (#2097); also in 0.6.0.
- `ASM1toADM1` built on another model than the plant's reads the wrong nitrogen content (#2103).
- BSM1 and BSM2 leave the change in stored solids out of the sludge production and the OCI (#2095): 5.6 % in rain.
- BSM1 against the published weeks (Alex et al. 2008): the EQI of today's defaults is within 0.3 % in all six; 0.6.0's was 9 to 18 % low.
- Rain and storm on both versions: no regression in BSM2; BSM1 moves by its documented parameter set.

## H. Looked at and dismissed

Return sludge falling to zero when the feed is below the waste setpoint (correct); a growing film's derivatives
(finite-difference noise); a 12 % leak in a loop (an influent `step(sin(...))`, documented).
