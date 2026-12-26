# BSM2 with one model and with two

BSM2 run two ways: **A**, the shipped plant (`asm1` in the water line, `adm1` in
the digester, an interface each way), and **B**, the plant-wide core
(`../models/plantwide_core.yaml`) in every unit. #1824, step 3.

This is a **comparison between two models, not a validation**: a difference shows
that they differ, not which one is right.

Run it all with `python bsm2_comparison.py --jobs 2` (hours; `--report` prints the
tables of what has been run, a group name runs that group alone). The constants of
the plant-wide model may still change: these results are of 2026-12-24.

## Results (2026-12-24)

**No defect was found on the plant-wide side.** At steady state six of the ten
classed quantities agree. Nitrate, total nitrogen, BOD5 and sludge do not, and the differences set
out beforehand account for each of them. Whether that is enough to ship the model
is the owner's decision; this study does not recommend.

### Steady state

| | A | B | B against A | N contents | constants | processes | biomass inerts | all four | Class |
|---|---|---|---|---|---|---|---|---|---|
| COD, g/m3 | 47.8 | 46.4 | -3 % | -3 % | 68 % | -5 % | 1 % | 47.3 | agreement |
| BOD5, g/m3 | 2.34 | 2.07 | -12 % | -4 % | 143 % | -14 % | -1 % | 2.41 | explained in combination |
| TSS, g/m3 | 14.3 | 14.1 | -2 % | -17 % | 104 % | -12 % | 2 % | 14.3 | agreement |
| NH4, g N/m3 | 0.158 | 0.279 | +0.12 | 75 % | 122 % | -236 % | 8 % | 0.144 | agreement |
| NO3, g N/m3 | 9.20 | 12.27 | +3.07 | 58 % | -33 % | 34 % | 3 % | 9.21 | explained in combination |
| total N, g N/m3 | 11.25 | 13.64 | +2.39 | 70 % | -39 % | 32 % | 4 % | 10.72 | explained (N contents) |
| quality index, kg/d | 4844 | 5006 | +3 % | 182 % | -128 % | 29 % | 14 % | 4504 | agreement |
| sludge, kg TSS/d | 2683 | 2405 | -10.4 % | -3 % | 3 % | 0 % | 107 % | 2727 | explained (biomass inerts) |
| methane, kg CH4/d | 1065 | 1145 | +7 % | 3 % | -29 % | 4 % | 125 % | 1059 | agreement |
| oxygen, kg O2/d | 6270 | 6674 | +6 % | 70 % | 30 % | -2 % | 4 % | 6235 | agreement |

The four middle columns are the share of the gap each explaining run removes:
100 % reaches A, more overshoots it, a negative share widens the gap.

- **Nitrate.** With all four sets of choices taken from A, the plant-wide model
  gives A's nitrate, 9.21 against 9.20 g N/m3. So the gap comes from choices of
  constants, contents and processes, listed with their sources below. The one
  thing the four runs do not touch is soluble organic nitrogen, below.
- **Total N with all four** is 0.53 g N/m3 under A (10.72 against 11.25). By species:

  | effluent, g N/m3 | A | B | B, all four |
  |---|---|---|---|
  | NO3-N | 9.197 | 12.268 | 9.209 |
  | NH4-N | 0.158 | 0.279 | 0.144 |
  | soluble organic N, biodegradable | 0.559 | 0.009 | 0.042 |
  | soluble organic N, inert | 0 | 0.272 | 0 |
  | particulate organic N | 1.334 | 0.812 | 1.328 |

  Nearly all of it (0.52) is one difference: ASM1 releases soluble organic N as
  ammonium by a separate, slow process, and 0.56 g N/m3 leaves unconverted; the core
  releases it as the organisms take up `SF`, and almost none is left.
- **Sludge** is lower because the core digests more of the biomass: its decay leaves
  10 % inert, where BSM2's interface sets 32 % aside.
- **BOD5** is outside its band by 0.27 g/m3, on an effluent of 2.

**Opposite differences behind an agreement**

- Digester ammonium agrees (1323 and 1301 g N/m3), but B's digester receives 328
  kg N/d against A's 467 and B's sludge takes 105 kg N/d to disposal against 219:
  the core's inert solids hold a third of the nitrogen of ASM1's. **The nitrogen in
  the sludge is the largest difference between the plants**, and no effluent figure
  shows it.
- Methane agrees while biomass inerts and BSM2's constants pull it opposite ways.
- B has more ammonium and nitrate than A in every tank:

| g/m3 (A / B) | tank 1 | tank 2 | tank 3 | tank 4 | tank 5 |
|---|---|---|---|---|---|
| NH4 | 6.89 / 8.63 | 7.20 / 8.81 | 3.42 / 4.87 | 0.69 / 1.30 | 0.16 / 0.28 |
| NO3 | 3.94 / 6.22 | 2.22 / 4.69 | 5.52 / 7.99 | 8.41 / 11.37 | 9.20 / 12.27 |
| O2 | 0.01 / 0.00 | 0.00 / 0.00 | 0.47 / 0.40 | 1.43 / 0.74 | 1.37 / 0.65 |
| heterotrophs | 2245 / 2027 | 2245 / 2027 | 2247 / 2028 | 2246 / 2027 | 2242 / 2025 |
| nitrifiers | 167 / 165 | 167 / 165 | 167 / 166 | 168 / 167 | 168 / 167 |

| Digester and sludge | A | B |
|---|---|---|
| biogas, m3/d | 2709 | 2885 |
| CH4 partial pressure, bar | 0.662 | 0.670 |
| particulate COD destroyed | 54.2 % | 58.4 % |
| VFA, g COD/m3 | 133 | 105 |
| reactor solids, g TSS/m3 | 3717 | 3588 |
| sludge age (reactors), d | 17.8 | 17.8 |

**Set-up choices**

- Digester pH: 7.0 to 7.5 in B moves nitrate by 0.12 g N/m3, methane by 0.4 % and
  VFA from 79 to 168 g COD/m3. A's pH is 7.262, and stays between 7.22 and 7.28
  over the 14-day runs and between 7.23 and 7.31 over the year.
- Carbon dose: as `SF` instead of acetate, nitrate rises by 0.22 g N/m3, a
  fourteenth of the gap.

### What A's interfaces do

| kg/d | into the digester | out of it |
|---|---|---|
| COD lost | -0.5 (the N2 below, as COD) | 9.9 (dissolved CH4 and H2), 0.27 % |
| N lost | 0.30 (nitrate made N2), 0.06 % | 0.00 |
| COD relabelled inert | 615, 7.7 % | 112, 3.0 % |
| N moved into inerts | 37, 8.0 % | 5, 1.1 % |
| N relabelled ammonium | -0.2 | 21, 4.6 % |

What they lose is small. What they relabel is not: 726 kg COD/d leaves the
biodegradable pool by an interface's rule and not by a process. **Phosphorus:**
ASM1, ADM1 and the interfaces carry none, so they have no P error to report.

**A's plant balance is open by 8e-4 of its COD and 3e-4 of its N.** By the letter
of the protocol (1e-6) that is a defect. The interfaces' losses above account for
all of it (`tests/integration/test_plantwide_bsm2.py`), so it is a property of the
published interfaces and not of this code. B's balances close to 1e-9, and nothing
changes on the way to or from its digester.

### Fourteen days, days 7 to 14 (A / B)

| | dry | rain | storm |
|---|---|---|---|
| NH4, g N/m3 | 0.49 / 0.94 | 2.26 / 2.75 | 2.27 / 2.83 |
| NO3, g N/m3 | 5.97 / 8.17 | 4.32 / 6.89 | 4.22 / 6.77 |
| total N, g N/m3 | 8.45 / 10.22 | 8.75 / 10.85 | 8.83 / 10.89 |
| BOD5 | -12 % | -13 % | -13 % |
| quality index | +3 % | +3 % | +3 % |
| sludge | -10 % | -10 % | -10 % |
| methane | +8 % | +7 % | +7 % |

**Balances.** COD closes to 1e-13 in B and is open by 8e-4 in A, as at steady state.
Nitrogen is open by up to 1.3e-3 (B, storm). That is the settler's inventory: BSM2's
settler carries only the solids of each layer, so the nitrogen held there is an
estimate while it changes. With each layer's own composition carried instead
(`settler` group), the storm closes to 3e-14 in B, and in A leaves 0.2385 kg N/d and
11.204 kg COD/d, which are its interfaces' losses over the same days (0.2385 and 11.204).
That settler moves the storm's ammonium by 0.2 to 0.3 g N/m3 in both plants and no
gap by more than 0.11.

The gaps are close to those at steady state. The explaining runs were made at
steady state only, so these runs get no class.

### One year

The dry file's flow and load repeated, 9.5 to 20.5 °C, after a 91-day run-in:

| | A | B | |
|---|---|---|---|
| NH4, g N/m3 | 0.40 | 1.15 | +0.75, in its band |
| NO3, g N/m3 | 8.26 | 10.29 | +2.03, outside |
| total N, g N/m3 | 10.61 | 12.55 | +1.94, in its band |
| COD, g/m3 | 48.3 | 46.7 | -3 %, in its band |
| BOD5, g/m3 | 2.41 | 2.13 | -11 %, outside |
| TSS, g/m3 | 14.6 | 14.4 | -2 %, in its band |
| quality index, kg/d | 4850 | 5165 | +6 %, in its band |
| sludge, kg TSS/d | 2700 | 2413 | -11 %, outside |
| methane, kg CH4/d | 1085 | 1166 | +8 %, in its band |
| oxygen, kg O2/d | 6319 | 6597 | +4 %, in its band |

Through the year, as 14-day means (`--report` prints all 26):

| | coldest (9.5 °C) | warmest (20.5 °C) | smallest and largest gap |
|---|---|---|---|
| NH4, g N/m3, A / B | 0.69 / 1.83 | 0.28 / 0.71 | 0.42, 1.15 |
| NO3, g N/m3, A / B | 10.90 / 13.25 | 6.02 / 7.78 | 1.73, 2.37 |
| methane, m3/d, A / B | 1603 / 1710 | 1439 / 1562 | +6.7 %, +8.5 % |

The cold widens the ammonium gap past 1 g N/m3, though its yearly mean is in band.
B's COD closes to 1e-14 and A's is open by 8e-4, as above; N is open by 3e-4 or
less, the settler's estimate. No state is negative.

**Beside Grau et al. (2007)**, who ran an early BSM2 for a year with a single model
and with ASM1 and ADM1 (their curves read by eye, on another influent, so only the
size and the sign compare):

| | Grau et al., single model against two | here, B against A |
|---|---|---|
| soluble N in the effluent | mostly within 2 g N/m3, either way; about 4 above around day 40 | 1.5 to 3.0 g N/m3 above, all year |
| methane | about 10 % below for most of the year | 7 to 9 % above |

The differences are of the same size. Their methane difference has the other sign.
They put it down to how the decay of biomass is described, which is also what sets
ours (biomass inerts, above).

### Run time

Idle 4-core machine, one linear-algebra thread, median of three runs after the
first:

| | A | B |
|---|---|---|
| states | 188 | 252 |
| one right-hand side, ms | 0.086 | 0.065 |
| steady state: first compile / run, s | 111 / 0.34 | 65 / 0.39 |
| 14 dry days: first compile / run, s | 230 / 77 | 112 / 79 |
| steps, accepted + rejected | 7964 + 1675 | 7660 + 1592 |

The plant-wide model solves in the same time with a third more states, and
compiles in about half. Tolerances ten times tighter move no saved state by more
than 3e-5 of its scale.

### The other two levels, steady state

| g/m3 | core | bio-P | nitrite |
|---|---|---|---|
| states | 252 | 360 | 391 |
| NH4-N | 0.28 | 0.28 | 3.30 |
| oxidized N | 12.27 | 12.27 | 12.72 |
| methane, kg CH4/d | 1145 | 1145 | 1137 |

BSM2 has no anaerobic zone, and the PAOs, GAOs and anammox seeded at the start all
die out, so the bio-P level is the core here. COD, N and P close to about 1e-12.
The nitrite level's nitrifiers decay at measured rates, about three times ASM1's,
and nitrify less at 14.9 °C. With the seeds, the steady-state solver needed its
fall-back to a forward run at both levels.

### Checks

A reproduces BSM2's published steady state (`test_bsm2_steadystate.py`). Forward
runs of 400 days from the warm start reach both steady states to 6e-8. No state is
negative at steady state.

### Where each choice comes from

To judge which plant is nearer reality, the sources behind the four sets:

| Choice | A | B, the core |
|---|---|---|
| N in inert solids, g N/g COD | 0.06, BSM2 | 0.02, ASM2d (Henze et al. 1999) |
| N in biomass | 0.08, BSM2 | 0.07, ASM2d |
| Heterotroph and nitrifier constants | BSM2's ASM1 set at 15 °C | ASM2d |
| Nitrifier decay without oxygen | as with oxygen, ASM1 | 0.5 with nitrate, 0.15 without: measured, Siegrist et al. (1999) |
| Heterotroph decay without either | as with oxygen, ASM1 | 0.25 of it: our own choice |
| Fermentation in the water line | none, ASM1 | Barker & Dold (1997) |
| Hydrolysis without either | none, ASM1 | ASM2d, and first-order, Siegrist et al. (2002) |
| Biomass left inert on digestion | 32 %, BSM2's interface (Nopens et al. 2009) | 10 %, ASM2d; 20 % for the anaerobic groups, Siegrist et al. (2002) |
| Methanogenesis | ADM1, BSM2's constants | the same constants, with Siegrist et al.'s (2002) temperature dependence |

Both columns are mostly agreed constants, not measurements on one plant, so this
comparison cannot say which is right. Measured sludge nitrogen would separate them
best, since that is where they differ most.

## Protocol

Fixed before the first run (its own commit). A change made after a result was seen
is labelled so.

### Known beforehand

The bands below were not set blind. On BSM1 at 15 °C the core leaves NH4 2.74 and
NO3 13.41 g N/m3 against ASM1's 1.73 and 10.42, and on BSM2's digester feed it
makes 9 % more methane than ADM1. Nitrogen is expected to miss its band. Grau et
al. (2007, Fig. 5) found *less* methane with their single model.

### The plants

- **Level:** the core. BSM2 carries COD and N, nitrifies in one step and has no
  anaerobic zone. The bio-P and nitrite levels are run at steady state only, for
  their run time and balances, with 10 g P/m3 of influent phosphate, which
  BSM2 does not have. (Added after their first run: PAOs, GAOs and anammox are
  seeded at the start, since a group that was never there cannot die out.)
- **A** is `build_bsm2`, open loop, with BSM2's ASM1 constants and the default
  settler. **B** is made from A's own units and connections
  (`bsm2_plants.on_one_model`). It differs only in:
  - the model, with the names of its species, and solids at 0.75 g/g COD as in A;
  - the digester unit (`HeadspaceDigesterUnit`): same volumes, 35 °C, kLa and gas
    outlet, at a fixed pH of 7.26, BSM2's steady value (the core does not compute
    pH; its water line is at pH 7);
  - no interfaces, but the digested sludge returns to the temperature of its feed,
    as A's interface has it;
  - aeration, which also strips the gases the core declares;
  - the external carbon, dosed as acetate with the same COD. The core's `SF`
    carries 0.03 g N/g COD, which would add 24 kg N/d that BSM2 does not have.
- **The dose's effect on nitrate.** In the core, acetate and `SF` have the same
  growth rate, yield and half-saturation. `SF` differs in two ways: its N, and
  that it can be fermented, which loses at most 15 % of its COD as hydrogen.
  Dosed as `SF`, at most 122 of the 800 kg COD/d could be lost to denitrification,
  16 kg N/d or 0.8 g N/m3 of nitrate. One steady run with the dose as `SF`
  measures the two together.
- **Influent:** SS to `SF`, XS to `XS`, XB_H to `XH`, XI and XP to `XI`, SI to
  `SI`, alkalinity to inorganic carbon; ammonium is what keeps total N. The core's
  organics hold less N than ASM1's, so its influent ammonium is 33.3 against
  23.9 g N/m3, of which 3.7 is N that ASM1 keeps in inert solids.

### Runs

1. Steady state at BSM2's constant influent (14.858 °C), checked for stability and
   by a long forward run. For B also at digester pH 7.0 and 7.5.
2. The shipped 14-day dry, rain and storm influents (synthesized, not BSM2's
   official series), from each plant's own steady state, scored over days 7 to 14.
3. One year, against the size of the differences in Grau et al. (2007, Figs. 4
   and 5): the dry file's flow and load repeated, with a yearly temperature cycle
   of about 9.5 to 20.5 °C, after a 91-day run-in.

### Quantities

- **Effluent**, flow-weighted means: COD, BOD5 (0.25 of the biodegradable COD),
  TSS, NH4, NO3, TKN, total N and BSM2's quality index, by one formula for both.
- **Sludge:** kg TSS/d to disposal, its COD and N, reactor solids, sludge age.
- **Biogas:** kg CH4/d, gas flow, CH4 share, particulate COD destroyed, digester
  ammonium and VFA. Oxygen transferred.
- **Per tank:** NH4, NO3 and each biomass group, so that two large opposite
  differences are not hidden in an effluent mean inside its band.
- **A's digester pH** over each run, beside B's fixed 7.26.
- **Interfaces** (A), kg/d and % of what crosses, each way: COD and N in minus
  out; and what is relabelled with its total unchanged (biodegradable COD to
  inert, organic N to ammonium). B's are zero by construction, which is checked.
  Neither ASM1, ADM1 nor the interfaces carry phosphorus.
- **Plant balances** of COD and N, both plants.
- **Run time:** compile and run apart, median of 3 on an idle machine; states,
  steps, cost of a right-hand side; same tolerances, with one tighter run each.

### Classes

- **Agreement:** within 10 % of A for COD, BOD5, TSS, quality index, sludge,
  methane and oxygen; within 1 g N/m3 for NH4 and NO3 and 2 for total N.
- **Explained:** outside, but one of these runs alone removes at least two thirds
  of the gap:
  - (a) *N contents*: the core with ASM1's (0.08 in biomass, 0.06 in inert solids,
    0 in soluble inerts, BSM2's XND/XS of 0.0443 in `XS` and `SF`);
  - (b) *constants*: BSM2's ASM1 yields, growth, decay, hydrolysis and
    half-saturation constants in the water line, wherever the core has a
    counterpart, with ASM1's temperature factors;
  - (c) *processes*: the core's own fermentation, slower decay without oxygen and
    first-order and anaerobic hydrolysis switched off in the water line;
  - (d) *biomass inerts*: 32 % of the biomass decaying in the digester left inert,
    as A's interface has it, instead of 10 % (20 % for the anaerobic groups).
  A run that overshoots A by more than a third of the gap does not explain it.
  (This last sentence was settled after A's and B's results were seen, before any
  explaining run's. It changes no class.)
- **Explained in combination:** no single run removes two thirds, (a) to (d)
  together do. Reported separately from *explained*.
- **Unexplained:** none of these.
- **Defect:** a balance open by more than 1e-6 of the inflow at steady state, a
  negative concentration, a steady state that is unstable or that the forward run
  does not reach, or a solve that fails.

In (b) to (d) the water line and the digester run on two copies of the core, so
that a constant can change in one of them.

## Source

Grau, P., Vanrolleghem, P. & Ayesa, E. (2007). BSM2 Plant-Wide Model construction
and comparative analysis with other methodologies for integrated modelling. *Water
Sci. Technol.* 56(8), 57–65. https://doi.org/10.2166/wst.2007.602
