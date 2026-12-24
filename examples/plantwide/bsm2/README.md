# BSM2 with one model and with two

BSM2 run two ways: **A**, the shipped plant (`asm1` in the water line, `adm1` in
the digester, an interface each way), and **B**, the plant-wide core
(`../models/plantwide_core.yaml`) in every unit. #1824, step 3.

This is a **comparison between two models, not a validation**: a difference shows
that they differ, not which one is right.

Run it all with `python bsm2_comparison.py --jobs 2` (hours; `--report` prints the
tables of what has been run, a group name runs that group alone). The constants of
the plant-wide model may still change: these results are of 2026-12-24.

Results so far are not written up here yet: the one-year run is in progress.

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
