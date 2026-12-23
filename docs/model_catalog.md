# Model catalogue

`aquakin` ships a library of ready-to-use reaction models spanning oxidation
chemistry, biological wastewater treatment, anaerobic digestion, sewer
processes, and mineral precipitation. Load any of them by name:

```python
import aquakin

model = aquakin.load_model("asm1")
print(model.summary())          # species, reactions, parameters, and references
print(model.references)         # the literature the model is built from
```

Every model carries its own literature `references`, per-species units and
descriptions, and default parameter and concentration vectors — see
[Getting started](getting_started.md) for the loading and inspection API, and
the [YAML model format](model_format.md) if you want to write your own.

Each entry below lists the model's size as *(species, reactions)*, as reported
by the compiled model itself; `model.references` lists the full citations.

A model's rate constants set the unit its time axis is read in: the
oxidation-chemistry models integrate in **seconds**, and the biological and
mineral-precipitation models in **days**. `model.time_unit` reports it, and `model.summary()` prints it.

## Oxidation chemistry

`ozone_bromate`
: Bromate (BrO₃⁻) formation during the ozonation of bromide-containing
  drinking water, with explicit hydroxyl-radical chemistry — the direct
  (molecular ozone) and indirect (·OH) oxidation pathways that together set the
  bromate yield, including ozone's reduction of hypobromite back to bromide,
  which consumes most of the ozone in a bromide-containing water, and the
  carbonate radicals (CO₃•⁻) that OH makes from bicarbonate and carbonate,
  which oxidize hypobromite and bromite on towards bromate. *(8 species,
  12 reactions.)* After Haag & Hoigné (1983), von Gunten & Hoigné (1994),
  Acero & von Gunten (2001) and Pinkernell & von Gunten (2001).

  Give the water's carbonate as its total, the species `C_T` (mol/L), and
  leave it out of `OH_scavenging`, which then holds the other scavengers
  only. At the default `C_T` of zero the carbonate radicals are off, and
  carbonate counted in `OH_scavenging` is a pure OH sink. As in von Gunten &
  Hoigné's mechanism, the carbonate radical has no sink but bromine, so a
  water rich in organic matter, which also scavenges it, gets too much
  bromate from it.

  **Validated:**
  - The steady-state ozone decay of Haag & Hoigné (1983), Table I: 0.69–1.00
    of the measured rate constant, median 0.86. The model is low throughout,
    and lowest (0.69–0.76) at pH 5.5–6.7, the pH of the bromite-route run
    below.
  - The bromate against ozone exposure of von Gunten & Hoigné (1994),
    Fig. 10, both with the OH radicals scavenged (the molecular pathway, with
    `C_T` at zero) and without (0.90–1.02 of the measured bromate, with
    2.5 mM `C_T`).

  **Not validated:**
  - **Fig. 10 with the OH radicals scavenged and `C_T` given:** the lowest
    point, near the paper's detection limit, comes out 1.57 times the measured
    bromate. The likely cause is the superoxide the scavenger's radicals make,
    which consumes carbonate radicals and reduces HOBr; the model has neither
    reaction.
  - **The pilot plant of von Gunten & Hoigné (1994), Table 3:** the model gives
    0.60–2.58 of the measured bromate, against 0.7–1.3 for the paper's own
    model. The pilot water's organic matter is not known.
  - **Without the carbonate radicals the OH pathway cannot match Fig. 10.**
    A calibration check (a fit to the same data, so not a validation) reaches
    it only with OH + Br⁻ at a tenth of its literature value.
  - **The bromite route** (Haag & Hoigné 1983, Fig. 4): the model gives
    0.89–1.28 of the measured bromate. Matching it needs `k_red` at the top of
    the paper's own range, and the run's measured bromine does not balance.

`uv_h2o2`
: UV/H₂O₂ advanced oxidation of a generic target micropollutant: hydrogen
  peroxide photolysis generates hydroxyl radicals that oxidize the target, in
  competition with background scavenging. The radicals OH leaves behind are
  carried too: HO₂•/O₂•⁻ from OH + H₂O₂, whose dismutation returns H₂O₂, and
  carbonate radicals from OH + HCO₃⁻/CO₃²⁻, which consume H₂O₂ and O₂•⁻.
  *(7 species, 10 reactions.)* After Glaze et al. (1987) and Liao & Gurol
  (1995), with rate constants from Buxton et al. (1988), Liao & Gurol (1995)
  and von Gunten & Hoigné (1994).

  `pH` is a required condition (the same field as `ozone_bromate`'s). Give the
  water's carbonate as its total, the species `C_T` (mol/L), and leave it out
  of `OH_scavenging`.

  **Validated:**
  - **The OH removal of atrazine** in MilliQ water in a collimated beam (Wols &
    Hofman-Caris 2012, Fig. 1), with `k_photo` built from the primary quantum
    yield 0.5 (two ·OH per H₂O₂ photolysed). The model matches the paper's
    own simulation at 150–450 mJ/cm² and the measurements at 150 and
    300 mJ/cm². At 450 mJ/cm² the measurement is near its detection limit, and
    the paper's model misses it as this one does.
  - **n-Chlorobutane and H₂O₂ in a CSTR** with 4–90 mM carbonate at pH 8.2
    (Liao & Gurol 1995, Fig. 4), within the paper's own criterion: mean
    relative error −8 % for the chlorobutane and −1.5 % for H₂O₂.
  - **H₂O₂ loss in pure water** (Liao & Gurol 1995, Fig. 2): an overall
    quantum yield of about 1.

  The target has no direct photolysis, so that part of a removal is the
  user's to add. A water's organic matter, which also consumes the
  carbonate radical, is not modelled.

## Activated sludge (ASM family)

The IWA Activated Sludge Models are the standard framework for biological
carbon and nutrient removal in wastewater treatment. `aquakin` ships the
reference models and several literature extensions. Concentrations are in
`g/m³` of COD, N or P, suspended solids in g TSS/m³, and alkalinity in mol/m³
for `asm1` (and `asm1_ammonia_limitation`) but kmol/m³ for the ASM2d and ASM3
models. They integrate in **days**. Each model's default concentrations are a
typical aerated mixed liquor (an established bio-P sludge for the models with
phosphorus-accumulating organisms), a starting point for trying the model.

`asm1`
: Activated Sludge Model No. 1, the reference model for carbon oxidation,
  nitrification, and denitrification (Henze et al. 1987). This is the
  textbook Gujer matrix the IWA benchmark simulation plants use, with the
  textbook 20 °C parameter values as its defaults. The benchmarks define their
  own parameter set: `build_bsm1` runs it by default, `bsm2_parameters`
  (`aquakin.plant.bsm`) gives it for BSM2, and with it the model reproduces the
  published BSM1 and BSM2 results. *(13 species, 8 reactions.)*

`asm1_ammonia_limitation`
: `asm1` plus a nutrient-availability switch: both heterotrophic growth rates
  carry an extra `[SNH]/(KNH_H + [SNH])` factor that shuts growth down as
  ammonia is exhausted. A recognized vendor-style extension (not part of the
  reference matrix); it is inert in ammonia-rich influent — matching `asm1`
  there — and only acts where ammonia is driven low. *(13 species, 8 reactions.)*
  It is **not validated against data**: no published data set isolates the
  switch. On BSM1 it reproduces `asm1` when ammonium is ample against `KNH_H`;
  at the default `KNH_H`, BSM1's aerobic tanks (1.7–8.3 g N/m³) leave up to 3 %
  more substrate, with nitrogen within 0.1 %. On a nitrogen-poor influent it
  stops heterotroph growth where `asm1` drives ammonium negative.

`asm2d`
: Activated Sludge Model No. 2d: ASM1 extended with biological phosphorus
  removal by polyphosphate-accumulating organisms (PAOs), denitrifying PAOs,
  and simple chemical phosphorus precipitation (Henze et al. 1999). As
  published, poly-P storage slows to zero as the stored fraction
  f_PP = XPP/XPAO reaches its maximum KMAX, but its inhibition term is
  negative for f_PP between KMAX and KMAX + KiPP (0.34 to 0.36 g P/g COD at
  the defaults). There the storage processes run backwards, releasing poly-P
  and returning oxygen (or nitrate from N₂). aquakin keeps the published form.
  The rate constants are at 20 °C and follow the temperature `T` through the
  published 10 °C and 20 °C values. Checked against the plain-ASM2d steady
  states of the BSM1-P benchmark plant (Gernaey & Jørgensen 2004, Fig. 5),
  run with the paper's 15 °C parameters: the effluent suspended solids match
  the published values; the effluent ammonium is about 12 % higher and the
  effluent phosphate up to 8 % lower than in the paper's own implementation.
  *(19 species, 21 reactions.)*

`asm2d_tud`
: The Delft (TU Delft) variant of ASM2d, with a metabolic description of the
  PAO storage/growth cycle in place of ASM2d's black-box bio-P kinetics
  (Meijer et al. 2001; Murnleitner et al. 1997). As published, the poly-P
  storage rate is inversely proportional to the stored fraction
  f_PP = XPP/XPAO, which makes it infinite when XPP is exactly 0. As a
  numerical guard that is not part of the published model, aquakin floors
  that 1/f_PP factor at f_min = 0.001 g P/g COD, so the rate is capped and
  finite down to XPP = 0. The floor is inactive whenever f_PP is above
  f_min, where the rate is exactly the published one. As published,
  glycogen and poly-P are formed from the PAO biomass, which PHA
  consumption forms from PHA, so a glycogen-formation process on its own
  returns some oxygen (or nitrate); only together with PHA consumption is
  it the physical conversion of PHA to glycogen. The PAO constants are
  Meijer's (2004, Table 6b). The rate constants are at 20 °C and follow the
  temperature `T`: ASM2's temperature dependence for the processes taken from
  it, as van Veldhuizen et al. (1999) set them, and for each PAO rate its own
  coefficient from Meijer (2004).
  Its rate equations, switching functions and constants are those of the
  reference TUD model (Meijer 2004, Tables 6a, 6b, 7a and 7b): poly-P storage
  has its own phosphate affinity, glycogen formation stops at a maximum
  glycogen fraction, and the PAOs have their own nutrient switches. The
  errata of Hauduc et al. (2010) to those tables are applied. Alkalinity
  does not limit nitrification, as published: a run with too little
  alkalinity can drive `SHCO` negative while nitrification continues, so
  watch `SHCO` with a low-alkalinity influent.
  Validated against the laboratory SBR cycles Meijer (2004, Figs 6.1 and 6.3)
  replots: Smolders et al.'s (1995a) anaerobic/aerobic cycles at sludge ages
  of 5, 8 and 20 d, and Kuba et al.'s (1996) anaerobic/anoxic cycles at 8 and
  14 d, each run as the reactor was operated. The anaerobic phase (PHB formed,
  phosphate released, glycogen consumed), the anoxic PHB and glycogen, and
  most of the aerobic PHB and the phosphate uptake match the measurements.
  Kuba's acetate uptake matches with the lab-scale uptake rate and
  half-saturation Meijer used for these reactors (RMS deviation 4–5 % of the
  acetate fed); with the shipped defaults it runs ahead of the measured
  uptake (15–29 %). Known limitations, with the shipped defaults: after the
  phosphate is taken up, aerobic PHA consumption slows too early and ammonium
  rises where the measured ammonium falls; anoxic phosphate uptake at 8 d stops
  with about 30 g P/m³ left; and the nitrate is used up faster than measured.
  A calibration check (fitting a few of the model's own rate constants within
  literature ranges, so not a validation) shows that these misses are
  parametric: the model matches all five cycles with in-range values.
  *(18 species, 22 reactions.)*

`asm2d_chemp`
: ASM2d with **saturation-index-driven** chemical phosphorus precipitation
  replacing the simple empirical metal model. Dosed ferric precipitates
  orthophosphate as strengite (FePO₄) and competes to form ferrihydrite
  (Fe(OH)₃), with the rate driven by the mineral saturation index — so the
  achievable effluent phosphate carries a pH-dependent floor. The bounded rate
  form keeps a dynamic solve differentiable. Each precipitate adds its formula
  mass to the suspended solids (XTSS), so the chemical sludge settles in the
  clarifier and counts in the sludge production. The worked example of the
  precipitation engine composed with a full biological model. *(20 species, 21
  reactions.)* Precipitation framework after Kazadi Mbamba et al. (2015).

  **Limitation:** it does not adsorb phosphate onto hydrous ferric oxide
  (HFO), which governs chemical phosphorus removal at neutral pH: above pH 5
  no ferric phosphate forms, and the residual phosphate is set by adsorption
  (Batstone & Flores-Alsina 2022, §3.2.2). So it cannot reproduce measured
  chemical-P removal at neutral pH: its residual phosphate comes from the
  solubility products alone. At 2 mM ferric and phosphate and its default
  20 °C it leaves about 0.05 mg P/L dissolved at pH 6 and 0.8 mg P/L at pH 7
  (0.13 and 2.3 at 25 °C). Only its thermodynamics are validated: on the
  strengite–Fe(OH)₃ coexistence line at pH 4–7, computed from the published
  constants, both minerals are saturated in the model. That check is close to
  a tautology, since it shares the two solubility products with the model;
  its Fe(OH)₃ pKsp, 37.4, is that of Batstone & Flores-Alsina (2022,
  Table 3.3).

  Against the chemical-P experiments of Szabó et al. (2008), run without
  biomass (so the numbers are for the chemical part alone): in their 11 min
  jar tests (Figs 1 and 8) it leaves 1.3 to 370 times the measured phosphate
  (median 28 times); in a 2.5 min mixer and 18 min reactor at pH 6.8 (system
  A, Tables 1–2) it removes all of it (under 0.001 mg P/L against 0.62
  measured), because at that residence time strengite grows faster than it
  washes out and Fe(OH)₃ does not; and with all the sludge recycled (sludge
  age 5.5 d, pH 7.2, system B) it leaves 1.6 mg P/L against 0.50. The ferric
  dose a plant needs cannot be read from it.

  **Solving at a high metal dose.** When the dose drives dissolved iron or phosphate far below
  the solve tolerance, the bounded driver is still very stiff near
  equilibrium, and a solve can stop with `StepBudgetError` or
  `StepCollapseError`. In our tests every solve that completed reached the
  same equilibrium to round-off. Whether one stops depends on the exact step
  sequence, so a change of `rtol`, `t_span`, saved times or machine can make
  or break it. Retrying with `IntegratorConfig(persistent_newton=True)`
  completed every failing case we tried but stopped one that had completed,
  so it is a retry, not a guarantee.

`asm3`
: Activated Sludge Model No. 3: a revision of ASM1 in which stored internal
  products, rather than direct substrate uptake, mediate heterotrophic growth,
  giving a cleaner separation of storage and growth (Gujer et al. 1999). The
  rate constants are at 20 °C and follow the temperature `T` through the
  published 10 °C and 20 °C values. *(13 species, 12 reactions.)*
  The shipped defaults are Gujer et al.'s (1999). The set validated against
  data is Koch et al.'s (2000) calibrated one (their Table 3), which a user
  passes as parameters: with it the model reproduces Koch's aerobic
  respiration on wastewater at 15 °C and anoxic denitrification at 20 °C
  within the scatter of the measurements, with the unpublished initial
  biomass and substrate estimated as the paper did. The shipped defaults miss
  the same data by 2.8–4.2 times the measurements' scatter. At 10 °C Koch's
  own set gives a storage rate about 45 % above the measured one, a finding
  about Koch's data or table rather than the model. A calibration check, which fits the same data and so validates
  nothing, shows the acetate tests can be matched with the storage rate,
  maximum growth rate and substrate affinity inside their published ranges.
  The 10 °C test is matched only with the growth rate at the bottom of its
  range.

`asm3_biop`
: ASM3 extended with the EAWAG Bio-P module (Rieger et al. 2001):
  phosphorus-accumulating organisms store PHA, take up and release
  polyphosphate, and grow aerobically and anoxically alongside ASM3's
  heterotrophs and nitrifiers. Its poly-P storage takes ASM2d's inhibition
  term, so between Kmax_PAO and Kmax_PAO + KiPP_PAO (0.20 to 0.25 g P/g COD at
  the defaults) storage runs backwards in the same way, as published. The
  rate constants are at 20 °C and follow the temperature `T` with the
  coefficients Rieger et al. (2001) give.
  *(17 species, 23 reactions.)*
  Not yet validated: at the PAO state Rieger et al. report for their batch
  test (their Fig. 3), the model releases phosphate 1.4–1.9 times as fast as
  measured, depending on the batch temperature, which is not reported. A calibration check matches the acetate uptake with qPHA at
  3 /d (ASM2d's value) instead of 6, but not the level the release reaches
  by the end of the anaerobic phase.

### Two-step nitrogen variants

These build on ASM3 to resolve nitrogen conversions the lumped models cannot —
nitrite as an explicit intermediate, nitrous-oxide emission, anammox, and
comammox. Each closes COD, nitrogen, and charge balances to machine precision.

`asm3_2step`
: ASM3 with **two-step nitrification and denitrification** (Kaelin et al.
  2009): nitrite (NO₂) is carried explicitly, the single autotroph splits into
  ammonia-oxidizing (AOB) and nitrite-oxidizing (NOB) organisms, and each
  denitrification step is resolved separately. Resolves nitrite peaks and the
  nitrite shunt, and is the basis for the N₂O, anammox, and comammox variants.
  *Validated* against Kaelin et al.'s batch tests: the AOB and NOB net growth
  rates at 8–30 °C (Table 5, Fig. 3; at air saturation the AOB sit about
  1.4 times above the measured points, within twice their scatter), and the
  nitrite peak of the anoxic tests with and without acetate (Fig. 4), run with
  the paper's batch-fit reduction factors. The shipped reduction factors and
  AOB growth rate are Kaelin et al.'s pilot-plant set (Table 7); with them the
  nitrite peak is 1.5 against 4.5 g N/m³ measured with acetate, and 0.5
  against 2.5 without substrate.
  **Nitrite build-up at about 20 °C.** With the shipped growth rates the NOB
  have almost no margin at a sludge age of about 9 days and 20 °C, and on
  BSM1 (20 °C, DO 2 g O₂/m³ in the aerated tanks, constant influent) they
  wash out: over
  150 days the NOB in the last tank fall from 60 to under 0.1 g COD/m³, and
  effluent nitrite rises to 7.8 g N/m³ while nitrate falls to zero. This is
  the source model's own behaviour, not an import error: the shipped
  `muNOB` (0.65 d⁻¹) and NOB decay are Kaelin et al.'s (2009, Tables 2 and 7),
  and in their pilot plant above 20 °C "the NOB get progressively washed out
  … and nitrite started to accumulate", because the AOB's maximum net growth
  rate is slightly above the NOB's. Kaelin et al. advise keeping the maximum
  growth rates as calibration parameters: before using the model for a plant
  at a short sludge age, calibrate `muNOB` (and `muAOB`) to its data.
  `asm3_2step_n2o_nhx` behaves the same on BSM1 (effluent nitrite 7.1 g N/m³
  after 150 days, NOB 60 → 1.4 g COD/m³); the anammox and comammox variants
  were not run there.
  *(15 species, 19 reactions.)*

`asm3_2step_n2o`
: `asm3_2step` extended with the two-pathway AOB **nitrous-oxide (N₂O)** model
  of Pocquet et al. (2016), resolving the AOB electron-transport intermediates
  (hydroxylamine, nitric oxide) and both the NN and ND N₂O production pathways.
  Reproduces the observed rise of N₂O with nitrite and its peak at intermediate
  dissolved oxygen. Ammonia oxidation is Monod in free ammonia with the
  published affinity of 0.2 g N/m³, estimated in a nitritation reactor at
  pH 8.3 and 28 °C; at mainstream pH and temperature that affinity starves the
  AOB, so for a mainstream plant use `asm3_2step_n2o_nhx` (or `asmn_n2o`). The N₂O production
  rates are the HAO rate times the published reduction factors, so they follow
  it with temperature.

  **Where the N₂O constants were fitted.** The N₂O constants (the NN and ND
  reduction factors and the affinities of those pathways for hydroxylamine,
  NO, free nitrous acid and oxygen) are Pocquet et al.'s (2016, Table 5),
  calibrated on their batch tests (Table 1) of a nitritation culture with no
  NOB: 27.9 °C, pH 8.3 ± 0.2 (8.4–8.6 by the tests' free nitrous acid), an
  ammonium spike of 10.5 g N/m³, nitrite 10–120 g N/m³ (free nitrous acid
  0.07–0.95 µg N/L) and DO 2 g O₂/m³. The three N₂O models reproduce those
  tests' N₂O emission factors, the data the paper calibrated on, so this is a
  calibration check rather than an independent validation. They give too
  little of the tests' NO emissions (0.069 % of the ammonia oxidized,
  measured): `asm3_2step_n2o` and `asm3_2step_n2o_nhx` about a third,
  `asmn_n2o` about a fifth (0.015 %). A calibration check (fitted to the same data, so
  not a validation) shows they cannot match the NO and N₂O together: raising
  the NO affinity of hydroxylamine oxidoreductase about 2.7-fold (4.7-fold for
  `asmn_n2o`) matches the NO, but the N₂O then falls 30 % short at high nitrite,
  and freeing more constants drives them to their bounds.

  **Independent data: the constants miss.** Run at each paper's measured
  conditions with the AOB intermediates at pseudo-steady state, the three N₂O
  models (`asm3_2step_n2o`, `asm3_2step_n2o_nhx`, `asmn_n2o`) give the same
  emission factors, and all miss:
  - Peng et al. (2014), 22.5 °C, pH 7.5, ammonium 18 and nitrite 0.5–1.5 g
    N/m³, DO 0.2–3: 2.4 to 6.4 times below the measured 2.4–10.6 %, and the
    modelled N₂O production falls as DO rises where the measured one
    plateaus.
  - Peng et al. (2015), the same laboratory, 22.5 °C, pH 7.5, ammonium 20 and
    nitrite 3–50 g N/m³, DO 0.35–3.5: from a third to twice the measured
    factors. Their dependence on DO has the measured shape, but from nitrite 3
    to 50 the modelled factor rises 7 to 8 times against about twice measured.
  - Law et al. (2013), an enriched AOB culture at 33 °C, pH 7.0, ammonium 500
    and nitrite 50–1000 g N/m³, DO 0.55: 53–67 % against about 1 % measured.

  So the N₂O predictions are supported only near Pocquet's conditions; away
  from them, including mainstream nitrite, treat them as uncalibrated and fit
  the N₂O constants to the plant's own data. Every AOB rate carries the same
  temperature correction, so the emission factor does not change with
  temperature in these models, and temperature does not explain the misses.
  *(18 species, 23 reactions.)*

`asm3_2step_n2o_nhx`
: `asm3_2step_n2o` with ammonia oxidation written as Monod in **total
  ammonium** (affinity 0.7 g N/m³, as in Sumo2 and Sumo4N) instead of free
  ammonia, for mainstream activated sludge. At pH 7 to 7.5 and 15 to 20 °C the
  free-ammonia form's 0.2 g N/m³ acts as 16 to 73 g N/m³ of total ammonium and
  the AOB wash out of a plant such as BSM1; on total ammonium they nitrify.
  Every other process and constant is `asm3_2step_n2o`'s, and in the source
  study's nitritation tests (pH 8.3, 28 °C) the two give the same N₂O emission
  factors. Its validation, and its limits at low nitrite, are those of
  `asm3_2step_n2o`. *(18 species, 23 reactions.)*

`asmn_n2o`
: The Activated Sludge Model for Nitrogen (ASMN) of Hiatt & Grady (2008), an
  ASM1-based model, with its ammonia oxidation replaced by the two-pathway AOB
  model of Pocquet et al. (2016). Both microbial groups make N₂O.
  The first AOB step, ammonia to hydroxylamine, keeps the ASMN ammonia
  oxidation rate law (process R9) and its constants: free ammonia is the
  substrate (affinity `K_NH3_AOB` 0.0075 g N/m³) with substrate inhibition
  (`KI9FA`, 1 g N/m³), free nitrous acid inhibits (`KI9FNA`, 0.1 g N/m³), and
  the oxygen affinity is 0.6 g O₂/m³. With it the AOB nitrify at mainstream
  pH and temperature: a 10-day-SRT chemostat at pH 7, 20 °C and DO 2 settles
  at the 0.92 g N/m³ of ammonia the law gives in closed form (Hiatt & Grady
  report 0.9 for their single-tank case), and BSM1 nitrifies to about
  1.5 g N/m³. The trade-off is at high free ammonia: in the Pocquet et al.
  (2016) batch tests (about 2 g N/m³ of free ammonia) the inhibition holds
  ammonia oxidation to 0.40–0.50 times the rate of the uninhibited Monod law
  those authors fitted, who did not consider ammonia inhibition, and its NO
  emissions there fall to about a fifth of the measured, against a third
  for the other two N₂O models. The N₂O emission factors of those tests are
  unchanged, as they are ratios to the ammonia oxidized. `KI9FA` and `KI9FNA` are ordinary parameters, so a user
  with high-ammonia data can recalibrate them.
  Heterotrophs denitrify in four steps (NO₃ → NO₂ → NO → N₂O → N₂), each with
  its own anoxic growth factor and nitric oxide inhibition, so anoxic zones can
  both produce and consume N₂O. AOB produce N₂O by the NN and ND pathways. NOB
  grow on free nitrous acid and can grow mixotrophically, and assimilative
  nitrate reduction supplies growth nitrogen when ammonia runs out. Free
  ammonia and free nitrous acid follow the `pH` and `T` conditions. State names
  follow ASM1 where the meaning is the same, but nitrate is `SNO3` and `SNO`
  is nitric oxide. Rate constants are the published 20 °C values. Only the AOB
  growth rate carries a temperature correction, and with it the AOB rates
  derived from it (ammonia and hydroxylamine oxidation and both N₂O
  pathways). Heterotroph growth, NOB growth, every decay rate, hydrolysis,
  ammonification and assimilative nitrate reduction have none, so at other
  than 20 °C those rates must be supplied. The salt, inhibitor, and
  priority-pollutant extensions of ASMN are not included. The nitrogen demand
  that drives assimilative nitrate reduction is written in g N, correcting the
  mixed units of the published equations. Its AOB N₂O validation, and its
  limits at low nitrite, are those of `asm3_2step_n2o`; matching the NO of
  the Pocquet tests needs a 4.7-fold NO affinity of hydroxylamine
  oxidoreductase rather than 2.7-fold.
  *(19 species, 20 reactions.)*

`asm3_2step_anammox`
: `asm3_2step` extended with **anammox** (anaerobic ammonium-oxidizing)
  bacteria (Strous et al. 1998, 1999), which oxidize ammonium with nitrite
  directly to dinitrogen. With AOB, NOB, and anammox all present the model
  supports partial-nitritation/anammox (PN/A) deammonification for sidestream
  autotrophic nitrogen removal. The anammox maximum growth rate is the
  0.065 d⁻¹ Strous et al. measured at 33 °C (about 0.018 d⁻¹ at 20 °C), so a
  PN/A tank must retain its sludge. Oxygen inhibits anammox strongly, so a
  well-mixed tank under continuous low aeration does not reach PN/A: the
  oxygen the AOB need leaves anammox a few per cent of its activity, and
  nitrite accumulates (`examples/pna_sidestream.py`). Full-scale single-stage
  PN/A relies on granules or biofilm shielding the anammox from the oxygen
  (Lu et al. 2018), which a homogeneous model does not represent; intermittent
  aeration separates the two steps in time and restores the removal
  (`examples/pna_intermittent_aeration.py`).
  *Validated* against the nitrogen conversions Strous et al. (1998, Table 3)
  measured in their enrichment reactor (nitrite, nitrate, dinitrogen and biomass
  per ammonium), and against the oxygen inhibition Strous et al. (1997)
  measured: at 0.5 % air saturation it removes no measurable nitrite, as they
  found. The inhibition constant `K_O2_AMX_inh`, 0.002 g O₂/m³, was fitted to
  those same batches (the 95 % profile upper limit, since the data bound it
  only from above), so that case checks consistency rather than prediction.
  *(16 species, 22 reactions.)*

`asm3_2step_comammox`
: `asm3_2step` extended with a **complete-ammonia-oxidizing (comammox)**
  organism parameterized from Kits et al. (2017). Comammox performs complete
  nitrification (NH₄ → NO₃) in a single organism with a very high ammonia
  affinity, so it out-competes canonical AOB at low ammonium — the documented
  niche differentiation. *Validated* against Kits et al.'s apparent ammonium
  affinity at 37 °C (0.84 µM total ammonium); the shipped maximum rate is
  about five times their measured V_max at that temperature. A calibration
  check against their rate data matches them only with `mu_CMX` = 0.08 d⁻¹,
  below the 0.15–0.69 d⁻¹ literature range. The growth rate's `theta`
  temperature correction has no optimum and is meant for about 10–30 °C;
  Kits et al. assayed at the organism's 37 °C optimum, outside that range, so
  the model's rates are not validated against their data. We found no
  published comammox kinetics at several mainstream temperatures to support a
  form with an optimum.
  *(16 species, 22 reactions.)*

## Anaerobic digestion

`adm1`
: Anaerobic Digestion Model No. 1 (Batstone et al. 2002) in its BSM2
  implementation form (Rosen & Jeppsson 2006): disintegration and hydrolysis,
  the acidogenic/acetogenic/methanogenic uptake reactions with pH, hydrogen,
  and free-ammonia inhibition, biomass decay, and a gas headspace with
  liquid–gas transfer and biogas outflow. pH is state-derived through the
  charge-balance speciation solver. The acid-base constants (ammonium,
  carbon dioxide), the Henry constants, the gas law and the water vapour
  pressure follow the temperature `T`, so the rates agree with the solved pH
  at any temperature; the kinetic constants are the 35 °C values whatever `T`
  is. Validated against the published BSM2 open-loop steady-state digester.
  *(29 states — 26 liquid + 3 gas — 25 reactions.)*

## Sewer processes (WATS)

The WATS (Wastewater Aerobic/anaerobic Transformations in Sewers) framework
models the carbon and sulfur transformations that drive sulfide generation and
odour/corrosion in sewers. `aquakin` ships the reference model. It integrates in
**days**.

`wats_sewer`
: The reference WATS model (Hvitved-Jacobsen, Vollertsen & Nielsen 2013):
  aerobic, anoxic, and anaerobic heterotrophic carbon turnover (growth,
  maintenance, hydrolysis, fermentation) coupled to the sulfur cycle —
  sulfate reduction to sulfide and chemical plus biological sulfide oxidation.
  pH is state-derived by charge balance. *(15 species, 34 reactions.)*
  The sulfur processes are validated against the papers they come from:
  - **Biofilm sulfide formation:** the field rates of Nielsen et al. (2008),
    Fig. 5, with the mixed domestic and industrial rate constant (0.0045 h⁻¹).
    With the shipped domestic-class `a_h2s` (0.0015 h⁻¹) the measured rates
    are 3.3 times the model's (geometric mean).
  - **Chemical oxidation:** the sterilized-wastewater batch of Nielsen et al.
    (2006), Fig. 2a. It lies inside the band of the low-rate and high-rate
    sets of Nielsen et al. (2004). With the shipped defaults (the average
    set) the first oxygen pulse runs out at about 1.2 h against 1.9 h
    measured.
  - **Biofilm oxidation:** the reactor run of Nielsen et al. (2005), Fig. 3,
    which lies within the replicate spread of `k_sox_f` once the
    heterotrophic `k_12_o2` is set from the run's first aeration cycle (0.89,
    as the paper did). With the shipped `k_12_o2` (4.0) the heterotrophs take
    the oxygen first and the sulfide stalls at 2.1–2.6 g S/m³ against
    1.0–0.01 g S/m³ measured.

  The heterotrophic carbon processes have not been validated against data.

## Mineral precipitation

These use the generalized saturation-index precipitation framework of Kazadi
Mbamba et al. (2015): each mineral declares its constituent ions, solubility
product, and supersaturation order, and the engine drives precipitation or
dissolution from the free-ion activities at the operating pH.

`precipitation_struvite_calcite`
: Precipitation and dissolution of struvite (MgNH₄PO₄) and calcite (CaCO₃) from
  an anaerobic-digester supernatant — the worked example of the precipitation
  framework. *(7 species, 2 reactions.)* Validated against the calcite
  titrations of Kazadi Mbamba et al. (2015a, Fig. 1), with the measured pH
  imposed and that paper's fitted rate coefficient (0.0025 /min): the dissolved
  calcium lies within the paper's 95% confidence bound on its fit. Its struvite
  solubility matches Ohlinger et al. (1998, Fig. 3, curve 3), the calculation
  at 0.1 M ionic strength without magnesium–phosphate complexes. Free Mg²⁺ and
  Ca²⁺ are the totals (no aqueous ion pairing; adding it is aquakin issue
  #1692), so the struvite solubility product is
  1.4–2.2× lower at pH 6–9.5 than Ohlinger's calculation with the complexes
  (curve 4). Calibration checks (fits to the same data, not validation) say
  the misses are this missing ion pairing, not a parameter: in the synthetic-wastewater
  titration of Kazadi Mbamba et al. (2015b, Exp. 1) magnesium falls 0.5–0.6 h
  early with that paper's struvite rate (3.2 ± 1.0 /h), and only a rate near
  0.45 /h, below every value that paper fits, delays it to the measured time.
  Ohlinger's measured equilibria (Table 2) would need a struvite pKsp near 13.6
  against his 13.26 ± 0.04, and the residual calcium of the calcite titrations
  (1–2 g/m³ at pH 12) a calcite pKsp of 7.3–7.7 against the published 8.48.
  The shipped calcite rate constant is that paper's fit (0.0025 /min = 3.6 /d,
  95% interval 2.6–5.5 /d), with which the titrations give a calcium residual
  sum of squares of 815 against the paper's 95% bound of 2765. The solubility
  products have no temperature correction.

`precipitation_metal_phosphate`
: Chemical phosphorus removal by ferric or aluminium dosing: the metal
  precipitates orthophosphate as the very insoluble FePO₄/AlPO₄ while competing
  to form the hydroxide, giving a pH-dependent floor on the achievable
  phosphate. *(7 species, 4 reactions.)* Because these minerals are so
  insoluble their kinetics are extremely stiff, which defeats gradient-based
  sensitivity analysis; two differentiable variants are provided:

  - `precipitation_metal_phosphate_equilibrium` — solves the precipitation
    **equilibrium** algebraically (`IAP = Ksp` with mass balance) via
    `model.precipitation_equilibrium(...)`, exact and `jax.grad`-clean.
  - `precipitation_metal_phosphate_bounded` — uses a bounded kinetic driver so
    a **dynamic** solve is differentiable, relaxing to the same equilibrium;
    its rate Jacobian is very stiff where an ion is driven far below its
    tolerance.

  **Limitation:** none of the three adsorbs phosphate onto hydrous ferric oxide
  (HFO), which governs chemical phosphorus removal at neutral pH: above pH 5
  no ferric phosphate forms, and the residual phosphate is set by adsorption
  (Batstone & Flores-Alsina 2022, §3.2.2). So they cannot reproduce measured
  chemical-P removal at neutral pH: their residual phosphate comes from the
  solubility products alone. At 2 mM ferric and phosphate and their default
  20 °C they leave about 0.05 mg P/L dissolved at pH 6 and 0.8 mg P/L at pH 7
  (0.13 and 2.3 at 25 °C). Only their thermodynamics are validated: the
  dissolved phosphate on the strengite–Fe(OH)₃ coexistence line at pH 4–7
  matches the closed form from the published constants. That check is close
  to a tautology, since it shares the two solubility products with the models;
  their Fe(OH)₃ pKsp, 37.4, is that of Batstone & Flores-Alsina (2022,
  Table 3.3).

  Against the chemical-P experiments of Szabó et al. (2008), at their
  default 20 °C, the residual phosphate depends on the contact time and on
  the models' kinetics rather than on the adsorption that sets it in
  practice, so the error has no fixed sign:

  - **Jar tests, 11–20 min** (Szabó's Figs 1 and 8, Fe/P 0.4–7.4, pH
    4.9–8.0). The power-law model removes too much at the doses plants use:
    at Fe/P 1.5 and pH 6.5–7.0 it leaves 0.05–0.10 mg P/L where Szabó
    measured 0.65–0.75. Over the 17 jar points its error is a factor of 4.3
    (root mean square of the log ratio), from 0.02 to 2.6 times the
    measurement. The bounded variant is too slow at this time scale: it
    leaves 1.3 to 370 times Szabó's measured phosphate (median 28 times).
  - **Continuous flow, short contact** (a 2.5 min mixer and an 18 min
    reactor at pH 6.8, Szabó's system A, Tables 1–2, measured 0.62 mg P/L):
    0.07 (power law) and 0.08 (bounded) mg P/L, removing almost all of it.
  - **Continuous flow with all the sludge recycled** (sludge age 5.5 d,
    pH 7.2, system B, measured 0.50 mg P/L): 1.2 (power law) and 1.7
    (bounded) mg P/L.
  - **The equilibrium variant** (unlimited contact) leaves, at Fe/P 1.4 and
    4 mg P/L, 0.05 mg P/L at pH 6.0, 0.43 at pH 6.8 and 1.7 at pH 7.2, and
    removes none from pH 7.5, where ferric dosing still removes most of it.

  In each case the removal is strengite formed before Fe(OH)₃ takes the
  iron, and how much survives depends on how long the solids stay. Use these
  models for the solubility chemistry, not to size a ferric dose.

  **Solving at a high metal dose.** When the dose drives a dissolved metal or phosphate far below
  the solve tolerance, the bounded driver is still very stiff near
  equilibrium, and a solve can stop with `StepBudgetError` or
  `StepCollapseError`. In our tests every solve that completed reached the
  same equilibrium to round-off. Whether one stops depends on the exact step
  sequence, so a change of `rtol`, `t_span`, saved times or machine can make
  or break it. Retrying with `IntegratorConfig(persistent_newton=True)`
  completed every failing case we tried but stopped one that had completed,
  so it is a retry, not a guarantee.
  For an equilibrium answer in a batch,
  `precipitation_metal_phosphate_equilibrium` solves the same chemistry
  algebraically.
