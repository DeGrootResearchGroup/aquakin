# Full-scale data for asm1 and adm1: what was checked (2026-12-24)

For #1742: a plant and a digester with measured inputs over a calibration
period and a separate test period. **None can be run from published data
alone.** Read this before searching again. "Held" means in the private
literature repository.

Several sources were seen only as abstracts, and the literature hosts were
blocked in the session, so a source not listed here is unknown, not rejected.

## asm1

| Plant and source | What it lacks | What to ask its authors for |
|---|---|---|
| Viikinmäki, Helsinki: Blomberg et al. 2018 and its SI (held, CC BY); Maktabifard et al. 2022 and its SI (held) | Influent flow, NH4 and solids over time (nowhere, not even in a figure); return and recycle flows; zone 3's aeration times; influent COD fractions | For one line, 8–19 and 25–30 April 2017, hourly: influent flow, NH4, solids; return, waste and recycle flows; DO and air by zone; temperature; MLSS; NH4 and NO3 at the reactor's end |
| Guéthary, France (membrane plant): Delrue 2008, thesis (held) | Blower on/off times for August 2006. Its oxygen inputs came from COD and nitrogen balances over 11 July–30 August, which include the test month, so they are circular. The second blower ran only from 8 August | Blower log, hourly influent, recycle, wasting and permeate data, July–August 2006 |
| Ibaraki, Japan: Zhao et al. 2027 (held) | Influent series, volumes, DO; "data available on request" | Everything for the 69 days (its own split is days 0–47 and 48–69) |
| Zele, Belgium: Petersen et al. 2002 (held, `test_asm1_zele_petersen.py`) | DO. All six days are already scored, and a constant does as well as the authors' own fit, so it cannot give an unseen test | The DO setpoints, perhaps in Petersen's 2000 thesis |

Two averaged periods (Viikinmäki's SI) are not a substitute: three numbers
against three constants, no steady state (five days against a nine-day sludge
age), and mean effluent ammonium depends on the daily peaks.

Not tests over time: Choubert et al.'s 13 plants (abstract only), Keskitalo 2010
(a modified ASM1 without nitrification), the bio-P plants held. Open sensor
data sets (Zenodo 21135508 and 24832738, Mendeley xmbxhscgpr) showed no influent
COD and no volumes in their descriptions.

## adm1

| Digester and source | What it lacks | What to ask its authors for |
|---|---|---|
| Oxley Creek, Brisbane: Batstone, Tait & Starrenburg 2009 (held). **The best case found**: two 2,570 m3 digesters, about 450 days, retention time about 100 to 13 d, thermally hydrolyzed activated sludge | Every series; its supplement has the Aquasim files, which may hold them | Per digester and day: feed and dilution flows; feed COD, VS, TKN, ammonia, acids; gas; digestate VS, acids, ammonia, pH, alkalinity; plant logs around day 300 |
| Near Lyon: Baquerizo et al. 2021 (held) | Daily flow and solids of each sludge (only statistics; Fig. 5a has the COD load) | Those, with gas and digestate data, raw and reconciled |
| Ankara: Ozkan-Yucel & Gökçay 2010 (held) | Nothing essential: runnable, but says little (below) | The gas meter's temperature and pressure basis |
| Two French digesters: Puig-Castellví et al. 2022 and its SI (held) | Feed flow, load and composition; gas only per kg COD fed | Not worth pursuing |
| Ozgun 2019, Ersahin 2018 (abstracts only) | Unknown | – |

**In a stable digester adm1 is a constant-yield model.** On the BSM2 digester,
23.6 % more feed COD gave 23.7–23.9 % more gas at hydrolysis rates from 0.15 to
10 1/d. So gas from normal operation cannot tell adm1 from "constant yield x
load", and a rule that asks it to do better cannot be met. A test needs acids,
ammonia or pH under a changed retention time, an overload or inhibition.

Points to keep if a case is taken up:

- Lyon: 13.5 % of the daily gas values were discarded for breaking a COD
  balance, which any COD-conserving model satisfies: say so beside a result, and
  do not score the interpolated values.
- Ankara: the COD:VS ratio of 1.42 was chosen after seeing the test period, and
  the whole-year mean gas printed in the setup text gives the test mean away.
- Oxley Creek: fit digester 1's first half and test digester 2's second half.
  The feed faults after day 300 were noticed because the authors' model did not
  fit, so do not drop those days without a plant log. Extract inputs and fitting
  data by script; an Aquasim file can hold the measured results too. adm1's
  ammonia inhibition is constant, so acclimatization would need a variant.
- Laboratory stress tests, both done (results in `docs/vv_adm1.md`): Izzett et
  al. 1992 (`adm1-izzett-protocol.md`) and Siegrist et al. 2002, Fig. 9a
  (`adm1-siegrist-protocol.md`).
- Siegrist et al. 2002, Fig. 10 (a full-scale shock load at Zürich-Glatt) cannot
  be scored: the industrial waste's composition is not printed. On made-up data,
  runs with the waste as sugar, protein or fat gave a highest acetate of 550, 700
  and 310 g COD/m3, and a verdict could be reached in none of 16 cases.
