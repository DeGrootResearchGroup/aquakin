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
Whether each model is implemented as published, and how it compares with
measurements, misses included, is in the
[Verification and validation](model_validation.md) section, one page per model.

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
  which oxidize hypobromite and bromite on towards bromate. Ozone's
  hydroxide-catalyzed decay consumes 3 ozone and forms 2 OH radicals per
  initiation at the rate Staehelin & Hoigné (1982, 1985) measured. *(8 species,
  12 reactions.)* After Haag & Hoigné (1983), Staehelin & Hoigné (1982, 1985),
  von Gunten & Hoigné (1994), Acero & von Gunten (2001) and Pinkernell & von
  Gunten (2001).

  Give the water's carbonate as its total, the species `C_T` (mol/L), and
  leave it out of `OH_scavenging`, which then holds the other scavengers
  only. At the default `C_T` of zero the carbonate radicals are off, and
  carbonate counted in `OH_scavenging` is a pure OH sink. As in von Gunten &
  Hoigné's mechanism, the carbonate radical has no sink but bromine, so a
  water rich in organic matter can get too much bromate from it. The model has
  no radical chemistry of organic matter: check it before using it for a
  natural water. Its `OH_Br_oxidation` makes HOBr with one OH radical where two
  electrons are needed ([both gaps](vv_ozone_bromate.md)).

  **Compared with measurements here, and met:**
  - The steady-state ozone decay of Haag & Hoigné (1983), Table I: 0.69–1.01
    of the measured rate constant, median 0.86. The model is low throughout,
    and lowest (0.69–0.76) at pH 5.5–6.7, the pH of the bromite-route run
    below.
  - The bromate against ozone exposure of von Gunten & Hoigné (1994),
    Fig. 10, both with the OH radicals scavenged (the molecular pathway, with
    `C_T` at zero: 1.10–1.34 of the measured bromate, median 1.20) and without
    (1.11–1.27, median 1.15, with 2.5 mM `C_T`). The model over-predicts
    bromate in both, by about a sixth to a fifth.

  **Compared, and missed:**
  - **Fig. 10 with the OH radicals scavenged and `C_T` given:** 1.32–1.85 of
    the measured bromate, the lowest point, near the paper's detection limit,
    the 1.85. The likely cause is the superoxide the scavenger's radicals make,
    which consumes carbonate radicals and reduces HOBr; the model has neither
    reaction.
  - **The pilot plant of Krasner et al. (1993), Table 3:** 0.8–1.4 of the
    measured bromate at 2.1–3.7 mg/L bromide. **In low-bromide water
    (0.22 mg/L) the model's bromate is not to be relied on:** 20 µg/L against 5
    measured, which is the reporting limit, and 38 against 27 at a higher ozone
    dose, with uncertain exposures ([the runs](vv_ozone_bromate.md#limits)).
  - **Without the carbonate radicals the shipped OH pathway cannot match
    Fig. 10** ([a calibration check](vv_ozone_bromate.md#calibration-checks)).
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

  **Compared with measurements here, and met:**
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

  **At full scale it misses** the H₂O₂ consumed (Audenaert et al. 2011: 1.6
  times measured, the published model 1.5); the radical chemistry is untested
  there.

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
  It is **not compared with measurements here**: no published data set
  isolates the switch. On BSM1 it reproduces `asm1` when ammonium is ample
  against `KNH_H`; at the default `KNH_H`, BSM1's aerobic tanks (1.7–8.3 g
  N/m³) leave up to 3 % more substrate, with nitrogen within 0.1 %. On a
  nitrogen-poor influent it stops heterotroph growth where `asm1` drives
  ammonium negative.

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
  At full scale: at Hardenberg (Meijer et al. 2001) the defaults meet 2 of 9
  measured averages, the authors' calibrated constants 8; at Holten (van
  Veldhuizen et al. 1999) it does not nitrify with either. A diagnosis after the
  fact traces that mainly to its glycogen formation rate (Meijer 2004), which
  differs from the 1999 paper's, together with how much phosphorus the influent
  is taken to carry ([its page](vv_asm2d_tud.md)). Its nitrifiers have their own phosphate affinity, `KP_A`
  (0.01 g P/m³, as `KP_H`); with aerated phosphate below it they wash out and
  ammonium goes unnitrified. Meijer et al. (2001) set `KP_A` to 0.001.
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
  (0.13 and 2.3 at 25 °C). Only its thermodynamics are verified: on the
  strengite–Fe(OH)₃ coexistence line at pH 4–7, computed from the published
  constants, both minerals are saturated in the model. That check is close to
  a tautology, since it shares the two solubility products with the model;
  its Fe(OH)₃ pKsp, 37.4, is that of Batstone & Flores-Alsina (2022,
  Table 3.3).

  Against the chemical-P experiments of Szabó et al. (2008), its chemical
  part is not for residual phosphate at neutral pH: it leaves up to 370 times
  the measured phosphate in their jar tests and removes all of it in their
  short-contact continuous system. At a high metal dose a solve can stop; see
  *Solving at a high metal dose* under `precipitation_metal_phosphate`.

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
  At the PAO state Rieger et al. report for their batch test (their Fig. 3),
  a calibration check, the model releases phosphate 1.4–1.9 times as fast as
  measured; qPHA at 3 /d (ASM2d's) matches the acetate uptake. Against
  independent data the match is partial: its `YPO4` (0.35) lies within
  Haarlem's measured 0.29 ± 0.04 g P/g COD, but an acetate-fed PAO
  enrichment (Smolders et al. 1995a) releases 20–30 % more phosphate and
  stores more PHA (no glycogen state), beyond what published constants reach.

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
  temperature correction has no optimum and is meant for about 10–30 °C; Kits
  et al. assayed at the organism's 37 °C optimum, outside that range, so
  the model misses their rate there. We found no published comammox
  kinetics at several mainstream temperatures to support a form with an
  optimum.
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
  is. Verified against the published BSM2 open-loop steady-state digester.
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

  The heterotrophic carbon processes compute the book's equations
  (checked to round-off). Against oxygen-uptake data: the shipped `y_hw`
  (0.55) uses about 25 % more oxygen per gram than Vollertsen's
  wastewater; the shipped `k_12_o2` (4) gives 1.3–2.4 times Bjerre's
  biofilm rates at 20 °C (published 0.89–6: calibrate it to the sewer); the
  shipped set does not reproduce the shape of raw-wastewater OUR curves
  (peaks a quarter high), even recalibrated. Anoxic growth is untested.

## Mineral precipitation

These use the generalized saturation-index precipitation framework of Kazadi
Mbamba et al. (2015): each mineral declares its constituent ions, solubility
product, and supersaturation order, and the engine drives precipitation or
dissolution from the free-ion activities at the operating pH.

`precipitation_struvite_calcite`
: Precipitation and dissolution of struvite (MgNH₄PO₄) and calcite (CaCO₃) from
  an anaerobic-digester supernatant — the worked example of the precipitation
  framework. *(7 species, 2 reactions.)* Calcium pairs with
  carbonate, phosphate and hydroxide, and magnesium with phosphate and
  hydroxide (`ion_pairs:`; the NIST constants of
  Hauduc et al. 2015 for calcium, Ohlinger et al. 1998 for magnesium, the
  latter without a temperature correction; no sodium, potassium or chloride
  pairs, and no MgCO₃⁰ or MgHCO₃⁺). Validated against the calcite
  titrations of Kazadi Mbamba et al. (2015a, Fig. 1), with the measured pH
  imposed and that paper's fitted rate coefficient (0.0025 /min): the
  dissolved calcium lies within the paper's 95% confidence bound on its fit
  (residual sum of squares 2268 against 2765; 815 without the pairs). Its
  struvite solubility matches Ohlinger et al. (1998, Fig. 3) both without the
  magnesium–phosphate complexes (curve 3, at trace totals) and with them
  (curve 4, at the totals that saturate it, within 0.08 in pPs). Calibration
  checks (fits to the same data, not validation): Ohlinger's measured
  equilibria (Table 2) give a mean saturation index of +0.06 to +0.16 for a
  background ionic strength of 0.03 to 0.01 M (+0.31 to +0.45 without the
  pairs); in the synthetic-wastewater titration of Kazadi Mbamba et al.
  (2015b, Exp. 1), with that paper's struvite rate (3.2 /h), magnesium falls
  to half at 3.4 h against the measured 3.65 h (3.05 h without the pairs);
  and the calcite titrations end with 0.4 g/m³ of calcium at pH 12 against
  the measured 0.8–2.4. The shipped calcite rate constant is that paper's
  fit (0.0025 /min = 3.6 /d, 95% interval 2.6–5.5 /d); with the pairs the
  best fit lies near the top of that interval (5.5 /d gives 1168, 2.6 /d
  5695). The solubility products have no temperature correction.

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
    a **dynamic** solve is differentiable, relaxing to the same equilibrium
    (its rate Jacobian is very stiff where an ion falls far below tolerance).

  **Limitation:** none of the three adsorbs phosphate onto hydrous ferric oxide
  (HFO), which governs chemical phosphorus removal at neutral pH: above pH 5
  no ferric phosphate forms, and the residual phosphate is set by adsorption
  (Batstone & Flores-Alsina 2022, §3.2.2). So they cannot reproduce measured
  chemical-P removal at neutral pH: their residual phosphate comes from the
  solubility products alone. At 2 mM ferric and phosphate and their default
  20 °C they leave about 0.05 mg P/L dissolved at pH 6 and 0.8 mg P/L at pH 7
  (0.13 and 2.3 at 25 °C). Only their thermodynamics are verified: the
  dissolved phosphate on the strengite–Fe(OH)₃ coexistence line at pH 4–7
  matches the closed form from the published constants. That check is close
  to a tautology, since it shares the two solubility products with the models;
  their Fe(OH)₃ pKsp, 37.4, is that of Batstone & Flores-Alsina (2022,
  Table 3.3).

  Against the chemical-P experiments of Szabó et al. (2008) the error has no
  fixed sign, so these are not models for residual phosphate at neutral pH: in
  jar tests at Fe/P 1.5 the power-law model leaves 0.05–0.10 mg P/L where
  0.65–0.75 was measured, the bounded variant leaves up to 370 times the
  measured phosphate, and with recycled sludge both leave 2–3 times too much.

  **Solving at a high metal dose.** When the dose drives a dissolved metal or
  phosphate far below the solve tolerance, a solve can stop with
  `StepBudgetError` or `StepCollapseError`; in our tests every solve that
  completed reached the same equilibrium. Retrying with
  `IntegratorConfig(persistent_newton=True)` completed every failing case we
  tried but stopped one that had completed: a retry, not a guarantee. For an
  equilibrium in a batch, use `precipitation_metal_phosphate_equilibrium`.
