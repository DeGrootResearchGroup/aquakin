# BSM2 with one model and with two

BSM2 run two ways: **A**, the shipped plant (`asm1` in the water line, `adm1` in
the digester, an interface each way), and **B**, the plant-wide core
(`../models/plantwide_core.yaml`) in every unit. #1824, step 3.

This is a **comparison between two models, not a validation**: a difference shows
that they differ, not which one is right.

Run it all with `python bsm2_comparison.py --jobs 2` (hours; `--report` prints the
tables of what has been run, a group name runs that group alone). The constants of
the plant-wide model may still change: these results are of 2026-12-25, with 0.04 g
N/g COD in the core's inert solids.

## Results (2026-12-25)

**These are a rerun.** The first results (2026-12-24, #1854) had 0.02 g N/g COD in
the core's inert solids. That was raised to 0.04 because of nitrogen measured in
sludges (*Where each choice comes from*), not to come closer to BSM2. A's results
and the protocol, its bands included, did not change. What moved most in B at
steady state:

| B | inert N 0.02 | inert N 0.04 | A |
|---|---|---|---|
| NO3, g N/m3 | 12.27 | 11.54 | 9.20 |
| total N, g N/m3 | 13.64, explained (N contents) | 13.05, agreement | 11.25 |
| N in the sludge, kg/d | 105 | 157 | 219 |

No other quantity changed class.

**No defect was found on the plant-wide side.** At steady state seven of the ten
classed quantities agree. Nitrate, BOD5 and sludge do not, and the differences set
out beforehand account for each of them. Whether that is enough to ship the model
is the owner's decision; this study does not recommend.

### Steady state

| | A | B | B against A | N contents | constants | processes | biomass inerts | all four | Class |
|---|---|---|---|---|---|---|---|---|---|
| COD, g/m3 | 47.8 | 46.3 | -3 % | -1 % | 69 % | -5 % | 0 % | 47.3 | agreement |
| BOD5, g/m3 | 2.34 | 2.06 | -12 % | -2 % | 142 % | -13 % | -1 % | 2.41 | explained in combination |
| TSS, g/m3 | 14.3 | 14.1 | -2 % | -8 % | 93 % | -10 % | 1 % | 14.3 | agreement |
| NH4, g N/m3 | 0.158 | 0.218 | +0.06 | 49 % | 172 % | -293 % | 18 % | 0.144 | agreement |
| NO3, g N/m3 | 9.20 | 11.54 | +2.34 | 46 % | -29 % | 35 % | 11 % | 9.21 | explained in combination |
| total N, g N/m3 | 11.25 | 13.05 | +1.80 | 60 % | -35 % | 37 % | 14 % | 10.72 | agreement |
| quality index, kg/d | 4844 | 4940 | +2 % | 240 % | -166 % | 74 % | 61 % | 4504 | agreement |
| sludge, kg TSS/d | 2683 | 2401 | -10.5 % | -1 % | 3 % | 0 % | 105 % | 2727 | explained (biomass inerts) |
| methane, kg CH4/d | 1065 | 1144 | +7 % | 1 % | -29 % | 4 % | 127 % | 1059 | agreement |
| oxygen, kg O2/d | 6270 | 6548 | +4 % | 56 % | 52 % | -10 % | 14 % | 6235 | agreement |

The four middle columns are the share of the gap each explaining run removes:
100 % reaches A, more overshoots it, a negative share widens the gap.

- **Nitrate.** With all four sets of choices taken from A, the plant-wide model
  gives A's nitrate, 9.21 against 9.20 g N/m3. So the gap comes from choices of
  constants, contents and processes, listed with their sources below. The one
  thing the four runs do not touch is soluble organic nitrogen, below.
- **Total N with all four** is 0.53 g N/m3 under A (10.72 against 11.25). By species:

  | effluent, g N/m3 | A | B | B, all four |
  |---|---|---|---|
  | NO3-N | 9.197 | 11.540 | 9.209 |
  | NH4-N | 0.158 | 0.218 | 0.144 |
  | soluble organic N, biodegradable | 0.559 | 0.010 | 0.042 |
  | soluble organic N, inert | 0 | 0.272 | 0 |
  | particulate organic N | 1.334 | 1.010 | 1.328 |

  Nearly all of it (0.52) is one difference: ASM1 releases soluble organic N as
  ammonium by a separate, slow process, and 0.56 g N/m3 leaves unconverted; the core
  releases it as the organisms take up `SF`, and almost none is left.
- **Sludge** is lower because the core digests more of the biomass: its decay leaves
  10 % inert, where BSM2's interface sets 32 % aside.
- **BOD5** is below A's by 0.28 g/m3, on an effluent of 2.

**Opposite differences behind an agreement**

- Digester ammonium is close (1323 and 1274 g N/m3), but B's digester receives 376
  kg N/d against A's 467 and B's sludge takes 157 kg N/d to disposal against 219:
  the core's inert solids hold two thirds of the nitrogen of ASM1's. **The nitrogen
  in the sludge is the largest nitrogen difference between the plants**, 62 kg N/d
  against 48 in the effluent's nitrate, and no effluent figure shows it.
- Methane agrees while biomass inerts and BSM2's constants pull it opposite ways.
- B has more ammonium and nitrate than A in every tank:

| g/m3 (A / B) | tank 1 | tank 2 | tank 3 | tank 4 | tank 5 |
|---|---|---|---|---|---|
| NH4 | 6.89 / 8.14 | 7.20 / 8.30 | 3.42 / 4.43 | 0.69 / 1.08 | 0.16 / 0.22 |
| NO3 | 3.94 / 5.70 | 2.22 / 4.20 | 5.52 / 7.48 | 8.41 / 10.71 | 9.20 / 11.54 |
| O2 | 0.01 / 0.01 | 0.00 / 0.00 | 0.47 / 0.44 | 1.43 / 0.93 | 1.37 / 0.88 |
| heterotrophs | 2245 / 2026 | 2245 / 2026 | 2247 / 2027 | 2246 / 2026 | 2242 / 2024 |
| nitrifiers | 167 / 155 | 167 / 155 | 167 / 156 | 168 / 156 | 168 / 156 |

| Digester and sludge | A | B |
|---|---|---|
| biogas, m3/d | 2709 | 2882 |
| CH4 partial pressure, bar | 0.662 | 0.670 |
| particulate COD destroyed | 54.3 % | 58.5 % |
| VFA, g COD/m3 | 133 | 103 |
| reactor solids, g TSS/m3 | 3717 | 3577 |
| sludge age (reactors), d | 17.8 | 17.8 |

**Set-up choices**

- Digester pH: 7.0 to 7.5 in B moves nitrate by 0.11 g N/m3, methane by 0.4 % and
  VFA from 78 to 164 g COD/m3. A's pH is 7.262, and stays between 7.22 and 7.28
  over the 14-day runs and between 7.23 and 7.31 over the year.
- Carbon dose: as `SF` instead of acetate, nitrate rises by 0.35 g N/m3, a
  seventh of the gap.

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
| NH4, g N/m3 | 0.49 / 0.63 | 2.26 / 2.15 | 2.27 / 2.17 |
| NO3, g N/m3 | 5.97 / 7.84 | 4.32 / 6.65 | 4.22 / 6.57 |
| total N, g N/m3 | 8.45 / 9.78 | 8.75 / 10.22 | 8.83 / 10.26 |
| BOD5 | -12 % | -13 % | -14 % |
| quality index | 0 % | -2 % | -3 % |
| sludge | -10 % | -10 % | -10 % |
| methane | +8 % | +7 % | +7 % |

**Balances.** COD closes to 1e-13 in B and is open by 8e-4 in A, as at steady state.
Nitrogen is open by up to 7.9e-4 (B, rain). That is the settler's inventory: BSM2's
settler carries only the solids of each layer, so the nitrogen held there is an
estimate while it changes. With each layer's own composition carried instead
(`settler` group), the storm closes to 1e-13 in B, and in A leaves 0.2385 kg N/d and
11.204 kg COD/d, which are its interfaces' losses over the same days (0.2385 and 11.204).
That settler lowers the storm's ammonium by 0.29 g N/m3 in A and 0.13 in B, and moves
no gap by more than 0.16.

Nitrate is again outside its band and total N inside; ammonium changes sign in wet
weather, by about 0.1 g N/m3. The explaining runs were made at
steady state only, so these runs get no class.

### One year

The dry file's flow and load repeated, 9.5 to 20.5 °C, after a 91-day run-in:

| | A | B | |
|---|---|---|---|
| NH4, g N/m3 | 0.40 | 0.83 | +0.43, in its band |
| NO3, g N/m3 | 8.26 | 9.73 | +1.47, outside |
| total N, g N/m3 | 10.61 | 11.87 | +1.26, in its band |
| COD, g/m3 | 48.2 | 46.7 | -3 %, in its band |
| BOD5, g/m3 | 2.41 | 2.13 | -12 %, outside |
| TSS, g/m3 | 14.6 | 14.3 | -2 %, in its band |
| quality index, kg/d | 4850 | 4972 | +3 %, in its band |
| sludge, kg TSS/d | 2700 | 2410 | -11 %, outside |
| methane, kg CH4/d | 1085 | 1166 | +7 %, in its band |
| oxygen, kg O2/d | 6319 | 6486 | +3 %, in its band |

Through the year, as 14-day means (`--report` prints all 26):

| | coldest (9.5 °C) | warmest (20.5 °C) | smallest and largest gap |
|---|---|---|---|
| NH4, g N/m3, A / B | 0.69 / 1.41 | 0.28 / 0.47 | 0.18, 0.73 |
| NO3, g N/m3, A / B | 10.90 / 12.35 | 6.02 / 7.51 | 1.39, 1.53 |
| methane, m3/d, A / B | 1603 / 1709 | 1439 / 1561 | +6.6 %, +8.4 % |

The cold widens the ammonium gap, which stays in its band all year. B's COD closes to
1e-14 and A's is open by 8e-4, as above; N is open by 2e-4 or less, the settler's estimate. No state is negative.

**Beside Grau et al. (2007)**, who ran an early BSM2 for a year with a single model
and with ASM1 and ADM1 (their curves read by eye, on another influent, so only the
size and the sign compare):

| | Grau et al., single model against two | here, B against A |
|---|---|---|
| soluble N in the effluent | mostly within 2 g N/m3, either way; about 4 above around day 40 | 1.0 to 1.7 g N/m3 above, all year |
| methane | about 10 % below for most of the year | 7 to 8 % above |

The differences are of the same size. Their methane difference has the other sign.
They put it down to how the decay of biomass is described, which is also what sets
ours (biomass inerts, above).

### Run time

Timed with the first results' inert N, a constant that does not change the size of the
problem. Idle 4-core machine, one linear-algebra thread, median of three runs after the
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
| NH4-N | 0.22 | 0.22 | 1.93 |
| oxidized N | 11.54 | 11.54 | 12.35 |
| methane, kg CH4/d | 1144 | 1144 | 1137 |

BSM2 has no anaerobic zone, and the PAOs, GAOs and anammox seeded at the start all
die out, so the bio-P level is the core here. COD, N and P close to 1e-13.
The nitrite level's nitrifiers decay at measured rates, about three times ASM1's,
and nitrify less at 14.9 °C. The steady-state solver needed its fall-back to a forward
run at the bio-P level. Its lowest state is -1e-10, the solver's round-off.

### Checks

A reproduces BSM2's published steady state (`test_bsm2_steadystate.py`). Forward
runs of 400 days from the warm start reach both steady states to 6e-8. No state of
A or B is negative at steady state.

### Where each choice comes from

To judge which plant is nearer reality, the sources behind the four sets:

| Choice | A | B, the core |
|---|---|---|
| N in inert solids, g N/g COD | 0.06, BSM2 | 0.04, Koch et al. (2000), fitted to a sludge's nitrogen; within the range measured on sludges (0.02 in the first results, ASM2d) |
| N in biomass | 0.08, BSM2 | 0.07, ASM2d |
| Heterotroph and nitrifier constants | BSM2's ASM1 set at 15 °C | ASM2d |
| Nitrifier decay without oxygen | as with oxygen, ASM1 | 0.5 with nitrate, 0.15 without: measured, Siegrist et al. (1999) |
| Heterotroph decay without either | as with oxygen, ASM1 | 0.25 of it: our own choice |
| Fermentation in the water line | none, ASM1 | Barker & Dold (1997) |
| Hydrolysis without either | none, ASM1 | ASM2d, and first-order, Siegrist et al. (2002) |
| Biomass left inert on digestion | 32 %, BSM2's interface (Nopens et al. 2009) | 10 %, ASM2d; 20 % for the anaerobic groups, Siegrist et al. (2002) |
| Methanogenesis | ADM1, BSM2's constants | the same constants, with Siegrist et al.'s (2002) temperature dependence |

Both columns are mostly agreed constants, not measurements on one plant, so this
comparison cannot say which is right. Nitrogen measured in sludge would separate them
best, since that is where their nitrogen differs most. What was found gives the
inert solids a range, 0.028 to 0.062, which holds both plants' values (design note,
*Nitrogen in the inert solids*).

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
  23.9 g N/m3, of which 3.7 is N that ASM1 keeps in inert solids. (With 0.04 g N/g COD
  in the core's inert solids, as in the results above, 31.4 and 1.85.)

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

## Sources

Grau, P., Vanrolleghem, P. & Ayesa, E. (2007). BSM2 Plant-Wide Model construction
and comparative analysis with other methodologies for integrated modelling. *Water
Sci. Technol.* 56(8), 57–65. https://doi.org/10.2166/wst.2007.602

Koch, G., Kühni, M., Gujer, W. & Siegrist, H. (2000). Calibration and validation of
Activated Sludge Model No. 3 for Swiss municipal wastewater. *Water Res.* 34(14),
3580–3590. https://doi.org/10.1016/S0043-1354(00)00105-6
