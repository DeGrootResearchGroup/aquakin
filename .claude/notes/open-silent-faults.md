# Open faults that give a wrong result without a message

28 December 2026, 05:15 UTC, `main` at f553b318 (#2228). First written on 27 December from
the text of every open issue; the rows whose issue has since been closed are gone.
Each case was measured by the session that filed it, most of them on `main` in the
last days before. Not run again here, except #2102 and #2124. An open issue can be cured in
part: its ticked steps say what is done.

"Moves" is what a user would see change.

## A. Cured in part for 0.7.0, or built and held back

| Issue | Who meets it, and what goes wrong | Fix | Moves |
|---|---|---|---|
| #2081 item 1 | A design with very small numbers. A broken limit is called feasible | AG, held for after 0.7.0 | some designs |
| #2077 | The BSM1 closed loop on `asmn_n2o`. Its nitrate loop holds nitric oxide | AI: the default moves with #2198's cure | results of that plant |
| #2076 | A derivative by a concentration of exactly zero is halved | SS, #2193, after 0.7.0: it sent `steady_state()` of a digester to a soured state | gradients at zero |
| #2014 items 2 and 5 | Plants with parallel trains, a thickener or an SBR: single figures of the evaluation | open | figures of those plants |

## B. No fix is written, and a refusal or a warning would be small: next version

| Issue | Who meets it, and what goes wrong | Proposed |
|---|---|---|
| #2015 | A scenario that sets a tank's temperature when the feed carries one. The setting has no effect, and the results print it as used | warn |
| #2041 item 1 | `steady_state()` of a plant with an SBR. It says converged with no effluent flow | refuse, and say to run cycles |
| #2025 | A study run in time without `t_eval`. A storm is judged on its last instant and called a mean | refuse, and ask for `t_eval` |
| #2130 | Five pKa settings of the ASM1 and ADM1 interfaces do nothing | remove or refuse them |
| #2098 | A digester's gas read from its liquid stream is 0. A limit on it is always met (a fit now warns) | refuse |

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
| #2229, #2230 | The Model tab ignores the file's own value typed over a set's, and saves a unit the set's value cannot be converted to | none; `check()` lists the second |
| #1900, #1960 | The editor does not show the warnings of a run, such as BSM1 on plain `asm1` at 15 °C (19.3 g N/m³ of ammonia for 1.73) | near the top for the next version |
| #2225 | BSM2 without `params=` runs on `asm1`'s general parameters | the owner chooses; next version |
| #2224 | The editor's Save and Open can stay grey: not a wrong result, listed in the known limits | UU, next version |
| #2160 | An operating cost takes default USD prices for what was not priced. It now lists and marks them (#2222) | the rest of #2160 |
| **Gradients:** #2141, #2162, #2074, #2102, #2158, #2159 | A gradient, fit or uncertainty where something switches, or by a value that is exactly zero. The simulation is right | AD has part of #2074; SS looks at #2102 |

## D. The fix is in an open PR

#1887, #1888, #1889: #2231 (ZZ), green and cleared by the morning of 28 December or in the
next version.

Loud faults, which stop with an error, are left out: #1868, #1981, #2051, #2068,
#2086, #2101, #2149, #2150, #2154.
