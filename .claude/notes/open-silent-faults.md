# Open faults that give a wrong result without a message

27 December 2026, 04:30 UTC, `main` at 2e414f0a. From the text of every open issue.
Each case was measured by the session that filed it, most of them on `main` in the
last three days. Checked here: no commit on `main` names any issue of groups A to C as fixed. Not
run again here, except #2102 and #2124. The state of a branch is what its session last
reported, mostly on 26 December.

"Moves" is what a user would see change.

## A. A fix is finished or nearly so, and waits for the owner: proposed for 0.7.0

| Issue | Who meets it, and what goes wrong | Fix | Moves |
|---|---|---|---|
| #2000, #2083 | An effluent limit with an averaging period, or on a maximum, percentile or time above. A met limit can fail and a broken one can pass (an SBR's TSS maximum 2211, where 0.1 is right) | X, `fix-limit-periods`, tested | limit verdicts |
| #2001, #2014 items 1 and 4 | A plant with an influent bypass, two trains, or a Takács clarifier as a thickener. The sludge age is wrong (4.0 d for 97.9 d) | X, `fix-srt-effluent`, tested | sludge age of those plants |
| #2062 | A plant on an N2O model. Its carbon footprint shows 0 for direct N2O | AI, `footprint-counts-n2o`, done | footprint and cost of those plants |
| #2077 items 1, 3, 4 | The BSM1 closed loop on `asmn_n2o`. Its nitrate loop holds nitric oxide | AI, `nitrate-loop-holds-nox`, done | results of that plant |
| #2064 | `calibrate(method="stable")` on a biofilm or plug-flow reactor. It fits a plain batch (3.6e-9 for 0.6) | AK, two refusals, done | an error where there was a wrong fit |
| #2084 | Anyone who exports a clarifier's, delay's or chlorine tank's state. The columns carry wrong species names | AF, `fix-unit-state-columns`, done | column names |
| #2081 items 1, 2 | A design with very small numbers. A broken limit is called feasible | AG, `design-relative-tolerances`, done | some designs |
| #1994, #1993 | A digester cooler than its feed gets negative heating, and a plain tank on `adm1` is mixed twice | MM, done in two versions; #2012 decides which | energy, OCI |
| #2076 | A derivative by a concentration of exactly zero is halved | SS, #2193, after 0.7.0: it sent `steady_state()` of a digester to a soured state | gradients at zero |
| #1972, #1980 | The editor's Model tab shows other values than the run uses, or an edit there has no effect | AB, tested; #1980 comes after #1966 | the editor only |

## B. No fix is written, and a refusal or a warning would be small: 0.7.0 if a session is free, else note it

| Issue | Who meets it, and what goes wrong | Proposed |
|---|---|---|
| #2015 | A scenario that sets a tank's temperature when the feed carries one. The setting has no effect, and the results print it as used | warn |
| #2041 item 1 | `steady_state()` of a plant with an SBR. It says converged with no effluent flow | refuse, and say to run cycles |
| #2012 | `adm1` in a tank that is not the digester unit. Methane is about 3 times too high in 1000 m³ | refuse, and name `ADM1DigesterUnit` |
| #2025 | A study run in time without `t_eval`. A storm is judged on its last instant and called a mean | refuse, and ask for `t_eval` |
| #2130 | Five pKa settings of the ASM1 and ADM1 interfaces do nothing | remove or refuse them |
| #2098 | A fit to a digester's gas read from the liquid stream. It returns its start as converged | refuse |

## C. Note it in 0.7.0 and cure it later

| Issue | Who meets it, and what goes wrong | Fix |
|---|---|---|
| #2026, #2091 | A fit of a very large rate constant with no transform. It returns its start as converged | QQ, needs its full tests; fits move |
| #2080 | Two parameters the data cannot tell apart, of very different size. One gets a narrow interval | AG, built, tests incomplete; the rule was revised |
| #2053 | `predictive_band` after a fit that also fitted a start. The band is too narrow early | AK, prototype, new option |
| #2016 | A steady state on a clock in seconds. It can stop too early and say converged | SS, prototype; the meaning of `tol` changes |
| #2011, #2019, #2020, #2021 | Inorganic solids added to a model, counted in some figures and not in others. `check()` and `evaluate` name them since #2112 | AO, prototype; recorded numbers move |
| #2078 | An organism added to `asm1`, ahead of a digester. Its COD and nitrogen vanish at the interface | AO, prototype (a refusal) |
| #2013 | An SBR followed by a fixed tank. The sludge age leaves the SBR out (0.29 d for 4.70 d) | none |
| #2042 item 1 | A primary clarifier whose sludge pump is at zero. The captured solids disappear | none |
| #2023 | `asm1` with soft water. It nitrifies on after the alkalinity is used up | docs done; a warning is not written |
| #2085 | Water that bypasses a UV unit. It is left out of the organism count | AF, docs, going in with MM's docs group |
| #2028 | `precipitation_struvite_calcite` away from 25 °C. Three calcium pairs have the wrong sign | AN, values missing; recorded numbers move |
| #2055, #2082 | A user's own model with both `speciation:` and `precipitation:`. The pH is wrong | AN, #2055 done, #2082 not |
| #2104 | `Plant(recycle_tol=None)`. Wrong states; the default is right | none |
| #2151 | `asm2d_chemp` at `rtol=1e-4`. A mineral returns late; the default `rtol` is right to 0.5% | none |
| #2148, #2124 | See the known limits | after 0.7.0; #2124 a documented limit |
| #2054 item 2 | A valve that opens and closes again within one step is missed | `dtmax`; docs in #2121 |
| #2006 items 1, 2, 5, 6 | Some mistakes in a user's model file are read another way | after the unit reader of #1985 |
| #2005 items 1, 2, 3, 7, 11 | The editor drops typed edits, or runs another flowsheet than the one shown | the rule is the owner's |
| #2065 item 2, #1431, #2109 | A fit's AIC or its "converged" is trusted too far | #2136 after 0.7.0 |
| #2175 | A derivative by a flow that is exactly zero (a closed pump, a split of 0). It is 0, and a fit that reaches 0 stays there. In 0.6.0 too | ZZ, after its two PRs |
| #2168 | A plant whose influent bypass is followed by a unit with a state. The sludge age is wrong (0.79 d for 26.0 d) | none |
| #2170 | A copied biofilm reactor after `jax.clear_caches()`. It can solve with the original's edited settings | none |
| #2201 | A user's own translator built on `IdentityTranslator`. Saving the flowsheet drops it, and the plant read back gives other results. In 0.6.0 too | An outside contributor's #2203, reviewed: the first to merge after 0.7.0 |
| #2205 | A controller that senses through such a translator reads 0 (0 for 101.1). In 0.6.0 too | AO, after 0.7.0 |
| #2207 | `ADM1toASM1` straight behind a digester that is not at 35 °C. The reject's alkalinity is off (16 % low at 55 °C in one case). In 0.6.0 too | TT, after 0.7.0 |
| #2198 | `steady_state()` lands on another true steady state than the plant reaches (washed out, a soured digester), from a start moved by 1 % in 3 of 30 cases. The digester in 0.6.0 too | SS, first in the next version, with #2077's default and #2076 | the steady states of such plants |
| #2217 | The editor drops an edit made in the first 5 to 20 ms (65 at most) after a unit's form appears, when another unit is then clicked. The same code is in 0.6.0 | UU found it; after 0.7.0 | the editor only |
| #2160 | An operating cost takes default USD prices for what was not priced | #2160 |
| **Gradients:** #2141, #2162, #2074, #2102, #2158, #2159 | A gradient, fit or uncertainty where something switches, or by a value that is exactly zero. The simulation is right | AD has part of #2074; SS looks at #2102 |

## D. The fix is in an open PR or has its place in the order: nothing to decide

#1988, #1915, #2099, #2059 (3h-b). #1991, #2073, #2042 item 2 (#2146). #2003, #2021
steps 1 and 2 (#2152). #2014 items 2, 3 and 5, #2004 (RR). #2035, #2046 (ZZ). #1887,
#1888, #1889 (#1947, #1949, #1951). #1856 (#1966). #2036, #2071 (QQ). #2142 (#2147).
#2037 (TT). #2103 (AO). #2070 (SS). #2087 (WW). #2095 (AF). #2145 (XX). #2052 and
#2054 item 1 (#2121). #2057 (cured by #2113; the Upgrading page is #2116).

Loud faults, which stop with an error, are left out: #1868, #1981, #2051, #2068,
#2086, #2101, #2149, #2150, #2154.
