# Model validation

This page shows how each shipped model compares with published data, and
keeps two questions apart:

- **Is it implemented as published?** Does the code compute what the source
  paper's model computes?
- **Does it describe the data?** With its default constants, how close does
  it come to measurements?

A "no" to the second question is common and expected. Wastewater models are
normally calibrated to the plant they describe, so a miss with the default
constants is not, by itself, a sign of a wrong implementation. Nor does a miss
that calibration closes prove the implementation right, which is why the first
question is answered separately; independent checks of every model against its
paper are being added (#1739). Where a model misses, a
**calibration check** fits a few of its constants, within their published
ranges, to the same data. If that closes the gap, the miss is one of constants,
and calibrating to your own plant will deal with it. The misses that matter are
the ones calibration does not close:

- the N₂O models cannot match the measured NO and N₂O together;
- the iron-phosphate models lack the adsorption that sets residual phosphate
  at neutral pH;
- `asm3_biop`'s anaerobic phase levels off where the model does not;
- `asm3`'s storage plateau on fermentation products (Koch Fig. 3) is reached
  only with a growth rate on its bound.

The comparisons are the validation tests under `tests/validation/`. The
figures are drawn from those same tests, with the same digitized data and the
same simulation set-up, so a figure cannot show a case the tests do not run.
Every shipped model that declares its species' composition is also checked to
conserve that COD, nitrogen and phosphorus in every reaction (to 0.1 %). The models themselves
are described in the [model catalogue](model_catalog.md).

## Evidence levels

- **Independent data:** measurements the model's constants were not fitted to.
- **Own source data:** the data the constants were fitted to, in the paper the
  model or the constant comes from. Agreement here shows the model is
  implemented as published more than that it predicts.
- **Benchmark only:** a published simulation or reference implementation, not
  measurements.
- **Not validated:** no comparison with measurements that the model passes.

## At a glance

Agreement is with the default constants unless the row says otherwise.

**Oxidation chemistry and sewers**

| Model | Use it for | Evidence; tested at | Agreement |
|---|---|---|---|
| `uv_h2o2` | OH-radical removal in UV/H₂O₂; not for direct photolysis of the target | **independent** (Wols) and **own source** (Liao & Gurol); 254 nm lab batch and CSTR, pH 6–8.2 | within the measured error at two doses, 6 % high at the third; carbonate case within 8 % on average |
| `ozone_bromate` | bromate from ozonated bromide; not for waters far from pH 5–8.5 | **own source**; 20 °C lab batches, pH 5.2–8.5 | ozone decay 0.69–1.01 of measured; bromate 1.10–1.34, over-predicted |
| `wats_sewer` | sulfide formation and oxidation in sewers; of the carbon processes, only the biofilm's order in DO and the recovery after an anaerobic period are tested | **independent** (carbon, two checks only: Bjerre; Tanaka & Hvitved-Jacobsen) and **own source** (sulfide); 20 °C, pH 7.6–8, field and lab | formation within the published class spread; default class gives a third of this catchment's rate; biofilm order in DO within the measured range, its rate 1.3–2.4× high |

**Activated sludge**

| Model | Use it for | Evidence; tested at | Agreement |
|---|---|---|---|
| `asm1` | COD and nitrogen removal; not for phosphorus | **benchmark only**; BSM1 and BSM2 plants, 15 °C | BSM1 effluent within 0.05 %; BSM2 states within 1 % |
| `asm1_ammonia_limitation` | ammonium-limited heterotrophs | **not validated**; BSM1, against `asm1` only | equals `asm1` where ammonium is ample |
| `asm3` | storage-based COD removal | **own source** (Koch's set); Swiss batch tests, 10–20 °C | Koch's set within the data's scatter; defaults 3–4 times it |
| `asm3_biop` | bio-P with ASM3; not for the anaerobic phase without calibration | **not validated**; one batch, anaerobic phase | default P release about twice measured; calibration closes it only in part |
| `asm2d` | N and P removal plants | **benchmark only**; BSM1-P plant, 15 °C | effluent solids within 0.1 g/m³; ammonium 11–13 % high |
| `asm2d_tud` | metabolic bio-P (PHA, glycogen) | **own source** (partly); lab SBRs, 20–25 °C, pH 7 | anaerobic plateaus within 10 %; 10–30 % misses elsewhere, all closed by calibration |
| `asm2d_chemp` | ASM2d with iron dosing; not for residual phosphate at neutral pH | **not validated**; pH 4–7, 25 °C (chemistry only) | consistent with the closed form to 0.07 in saturation index |

**Nitrogen**

| Model | Use it for | Evidence; tested at | Agreement |
|---|---|---|---|
| `asm3_2step` | nitrite as an intermediate; not for short sludge ages above 20 °C uncalibrated | **own source**; batch, 8–30 °C | AOB growth 1.4–1.5 times measured, NOB 0.8–0.9 times |
| `asm3_2step_anammox` | anammox stoichiometry and O₂ inhibition | **own source**; 32–33 °C enrichment | each conversion within 2 s.d. |
| `asm3_2step_comammox` | comammox ammonium affinity; not for rates at 37 °C | **own source**; pure culture, 37 °C | K_m within 2 s.d.; maximum rate 5.6 times measured |
| `asm3_2step_n2o`, `_n2o_nhx`, `asmn_n2o` | N₂O near the calibration conditions; not for N₂O elsewhere without calibration | **own source**; batch, 27.9 °C, pH 8.3–8.6; **independent** data missed | slope within 15 %; 2.4–6.4 times low on independent data |

**Digestion and precipitation**

| Model | Use it for | Evidence; tested at | Agreement |
|---|---|---|---|
| `adm1` | anaerobic digestion | **benchmark only**; BSM2 digester, 35 °C | steady state within 0.3–0.5 % |
| `precipitation_struvite_calcite` | calcite and struvite | **own source** (calcite), **benchmark only** (struvite); 25 °C, pH 6–11.9 | calcite within the paper's 95 % bound; struvite within 0.11 pPs |
| `precipitation_metal_phosphate` (all three) | iron phosphate thermodynamics; not for residual phosphate at neutral pH | **not validated**; pH 4–7, 25 °C | consistent with the closed form to 0.07 in log P |

In the figures, measured data are black markers with their error bars, and a
paper's own simulation a grey open marker. The default constants are a solid
blue line, a paper's own constants a dashed orange one, and a calibration
check a dotted green one, with its fitted values and standard errors (or "on
its bound"). The source of each figure's data is printed under it.

## uv_h2o2

**Evidence:** independent data (Wols & Hofman-Caris 2012, whose data no
constant was fitted to) and own source data (Liao & Gurol 1995, a source of the
model's radical chemistry).

**Implemented as published?** It reproduces Wols & Hofman-Caris's own
simulated removal (their approach C) within the reading error at all three
doses. The radical chemistry is checked only through the data below.

**Does it describe the data?** Yes, within the measured error at 150 and
300 mJ/cm²; at 450 mJ/cm² it removes 6 % more than measured, as the paper's
own simulation does.

```{figure} images/validation/uv_h2o2_oh_removal.png
:alt: OH-radical removal of atrazine against UV dose, model against measured and the paper's own simulation
:width: 85%

The model has no direct photolysis of the target, so the figure compares the
OH part of the removal: with H₂O₂ minus without.
```

```{figure} images/validation/uv_h2o2_carbonate.png
:alt: steady-state n-chlorobutane and H2O2 against the carbonate total, model against measured
:width: 85%

With carbonate, the model meets the paper's own criterion: a mean error of −8 %
for n-chlorobutane (below 12 %) and −1.5 % for H₂O₂ (below 5 %), with every
H₂O₂ point within the method's 10 % bias. At 47 mM carbonate the model's
n-chlorobutane is 0.81 of measured, a point the paper's own model also misses.
In pure water the H₂O₂ left is 0.59 against 0.61 measured.
```

Wols & Hofman-Caris's 2.7 × 10⁹ M⁻¹ s⁻¹ for OH + H₂O₂ (Table 2) is read as a
misprint for the 2.7 × 10⁷ the model uses: their own simulation needs it.

**Sources.** Wols, B.A. & Hofman-Caris, C.H.M. (2012). Modelling micropollutant
degradation in UV/H₂O₂ systems: Lagrangian versus Eulerian method. *Chem. Eng.
J.* 210, 289–297. Liao, C.-H. & Gurol, M.D. (1995). Chemical oxidation by
photolytic decomposition of hydrogen peroxide. *Environ. Sci. Technol.* 29(12),
3007–3014.

## ozone_bromate

**Evidence:** own source data: the rate constants come from these two papers.

**Implemented as published?** Checked only through the data below.

**Does it describe the data?** Bromate is over-predicted by about a fifth; the
ozone decay is under-predicted, beyond ±20 % at pH 5.5–6.7. Not for low-bromide
water: a 0.22 mg/L pilot run gets about four times its measured 5 µg/L.

```{figure} images/validation/ozone_bromate_ozone_decay.png
:alt: steady-state ozone decay constant against pH, model against measured
:width: 85%

Every row is within 0.69–1.01 of the measured decay constant (median 0.86),
0.69–0.76 at pH 5.5–6.7.
```

```{figure} images/validation/ozone_bromate_bromate.png
:alt: bromate against ozone exposure, two runs, model against measured
:width: 100%

Bromate is 1.10–1.34 of measured (median 1.20) with the OH radicals scavenged,
and 1.11–1.27 (median 1.15) with them active and the carbonate radicals they
make. Given as `C_T` instead of a pure OH sink, the carbonate raises the
scavenged run to 1.32–1.85: probably the superoxide that the scavenger's
radicals make, which the model does not have.
```

```{figure} images/validation/ozone_bromate_haag_calibration.png
:alt: bromate and HOBr against time, shipped defaults and a fitted k_red against measured
:width: 100%

Calibration check (Haag & Hoigné Fig. 4). The default k_red of 330 gives
0.89–1.28 of the measured bromate. Fitted within the paper's own spread
(280–430), it goes to 429, and the run then holds 10–14 µM more HOBr than
measured. The measured run loses about 17 µM more HOBr than its bromate
accounts for, so the miss is in the data's bromine balance.
```

**Sources.** Haag, W.R. & Hoigné, J. (1983). Ozonation of bromide-containing
waters: kinetics of formation of hypobromous acid and bromate. *Environ. Sci.
Technol.* 17(5), 261–267. von Gunten, U. & Hoigné, J. (1994). Bromate formation
during ozonation of bromide-containing waters: interaction of ozone and
hydroxyl radical reactions. *Environ. Sci. Technol.* 28(7), 1234–1242.

## asm1 and adm1

**Evidence:** benchmark only. These are compared with the IWA benchmark
plants' published reference results, not with measurements, so they have no
figure here.

**Implemented as published?** Yes, to the benchmarks' own precision:

- BSM1 (`asm1`): the open-loop dry-weather week's flow-weighted effluent
  within 0.05 % of every published average, the aeration and pumping energy
  to every published digit, and the sludge production within 0.18 %; the
  closed-loop steady state within 0.01 % in every tank.
- BSM2 (`asm1` and `adm1` together): every key activated-sludge state within
  1 %, the agreement the benchmark's own ring-test simulators reach; the
  digester within 0.5 % and its methane within 0.2 %.
- ADM1 alone, as the BSM2 digester: the steady state within 0.3 %.
- The benchmark units (the Takács settler and the primary clarifier) against
  independent transcriptions of their published equations, to rounding.

`asm1_ammonia_limitation` is compared only with `asm1` on BSM1: with ammonium
ample, their steady states are the same.

**Source.** Alex, J. et al. (2008). *Benchmark Simulation Model no. 1 (BSM1).*
IWA Task Group report. Gernaey, K.V. et al. (2014). *Benchmarking of Control
Strategies for Wastewater Treatment Plants.* IWA Scientific and Technical
Report No. 23.

## asm3

**Evidence:** own source data. The case runs Koch et al.'s parameter set
(their Table 3) on batch tests that were part of the set it was fitted on:
Fig. 4 is two of the respiration curves that confirmed it, and Fig. 5 the
anoxic test its yields were identified from. The default constants are Gujer
et al.'s (1999).

**Implemented as published?** Partly checked: the nitrifier processes read
the nitrifiers' own constants and have the published ASM3's signs (Henze et
al. 2000), and Koch's set reproduces Koch's batch tests.

**Does it describe the data?** With Koch's set, within the scatter of the
points about the authors' own curve (0.7–1.2 times it). The default Gujer
constants miss by 2.8–4.2 times, with more biomass than the sludge could hold.

```{figure} images/validation/asm3_koch_batch.png
:alt: oxygen uptake and denitrification rates of three batch tests, Koch's Table 3 and the shipped defaults against measured
:width: 100%

The biomass and slowly degradable COD of each mixture (and the dose of Fig. 5)
are not published, so they are fitted to each test, as the authors did.
```

```{figure} images/validation/asm3_koch_calibration.png
:alt: oxygen uptake of three acetate and fermentation-product tests, fitted kinetics against measured
:width: 100%

Koch's set misses Figs 2 and 3. Fitting qSTO, µH and KS within the published
range reaches Fig. 2: qSTO alone on the left (3.0 /d at 15 °C), all three on
the right (qSTO 3.5 /d), though the two imply different temperature
coefficients. Fig. 3 is reached only with µH on its lower bound, so that miss
is not one of constants.
```

**Source.** Koch, G., Kühni, M., Gujer, W. & Siegrist, H. (2000). Calibration
and validation of activated sludge model no. 3 for Swiss municipal wastewater.
*Water Res.* 34(14), 3580–3590.

## asm3_biop

**Evidence:** not validated. The model carries Rieger et al.'s own PAO
constants and misses their own data.

**Implemented as published?** Partly checked: the PAO and nitrifier processes
read their own constants, as the published model has them, but the anaerobic
phase does not reproduce the paper's.

**Does it describe the data?** No. The phosphate release runs at 460 g P/m³/d
at 20 °C against about 240 measured.

```{figure} images/validation/asm3_biop_anaerobic.png
:alt: phosphate and filtered COD in the anaerobic phase, shipped defaults and two fits against measured
:width: 100%

Fitting qPHA alone (2.98 ± 0.08 /d, ASM2d's value) reaches the filtered COD
but leaves the phosphate 3.9 g P/m³ high at 0.25 d. Three constants together
reach both only with KSS_PAO on its bound. The levelling-off by 0.25 d points
to a state the paper does not give, or a process the model lacks. The batch
temperature is not reported.
```

The aerobic and anoxic uptake phases are not tested: across the unreported
heterotroph biomass, slowly degradable COD and temperature, their misfit
ranges from −7 to +25 g P/m³.

**Source.** Rieger, L., Koch, G., Kühni, M., Gujer, W. & Siegrist, H. (2001).
The EAWAG Bio-P module for activated sludge model No. 3. *Water Res.* 35(16),
3887–3903.

## asm2d

**Evidence:** benchmark only. The reference is Gernaey & Jørgensen's
simulation of the BSM1-P plant, not measurements.

**Implemented as published?** Partly: the nitrifier and PAO processes read
their own constants, two of the published ASM2d's constants match in value,
and the decay and precipitation processes have its signs (Henze et al. 2000).
The benchmark's effluent solids agree within 0.1 g/m³, but its effluent ammonium
is 11–13 % higher and its phosphate 2–8 % lower than the paper's simulation.
The ammonium sits near the nitrifiers' washout, where a 3 % change in their
growth rate moves it by 9 %.

```{figure} images/validation/asm2d_bsm1p.png
:alt: effluent suspended solids, ammonium and phosphate against waste sludge flow, model against the paper's simulation
:width: 100%
```

Brun et al. (2002), the other ASM2d plant study, cannot be compared fairly:
its influent was reconstructed, and its model is a modified ASM2d.

**Source.** Gernaey, K.V. & Jørgensen, S.B. (2004). Benchmarking combined
biological phosphorus and nitrogen removal wastewater treatment processes.
*Control Eng. Pract.* 12(3), 357–373.

## asm2d_tud

**Evidence:** own source data, in part. The stoichiometry was derived from
these SBR experiments; the default kinetic constants are Meijer's full-scale
set, not fitted to them.

**Implemented as published?** Yes for the PAO rates: the corrected ones are
computed by hand from Meijer's Tables 6–7 at a chosen state and match, and
every process was compared with the tables row by row. Elsewhere it is checked
only through the data below.

**Does it describe the data?** The anaerobic phase does (plateaus within
10 %); the aerobic and anoxic phases miss by 10–30 %, and calibration closes
every miss.

```{figure} images/validation/asm2d_tud_smolders.png
:alt: acetate, phosphate, PHB, glycogen and ammonium over Smolders' cycles at three sludge ages, three parameter sets against measured
:width: 100%
```

```{figure} images/validation/asm2d_tud_kuba.png
:alt: acetate, phosphate, PHB, glycogen and nitrate over Kuba's cycles at two sludge ages, three parameter sets against measured
:width: 100%

Kuba's temperature is known only within 20–25 °C, so the model runs at both,
shaded between. The curves start after the 10 min fill.
```

With the default constants, the anaerobic PHB and phosphate release, the
glycogen and poly-P and most of the PHB consumption match the measurements
within their scatter. Kuba's acetate uptake matches with Meijer's lab-scale
constants for these reactors (dashed). The misses:

- the acetate uptake runs ahead of the measured one (by 15–29 % of the
  acetate fed), except at Smolders 8 d;
- after the phosphate is taken up, the aerobic PHB consumption slows too
  early, and the modelled ammonium rises where the measured one falls;
- the anaerobic phosphate release at Smolders 8 and 20 d is 10 % and 14 %
  low: the model releases 0.35 g P/g COD per acetate (Meijer's value at pH 7),
  Smolders measured 0.43;
- the aerobic phosphate uptake at Smolders 5 and 8 d (15 % and 11 %), the
  anoxic phosphate at Kuba 8 d (31 g P/m³ left against 1.0 measured) and the
  anoxic nitrate (peak 9.9 against 16.6 g N/m³ at 8 d).

**Calibration** (dotted) of a few of the model's own rate constants within
their literature ranges reaches every case, each value in range: the acetate
uptake rate qAc at Smolders 5 and 20 d (4.73 ± 0.04 and 5.60 ± 0.04 /d), the
aerobic qPHA, qGLY and qPP at Smolders 5, 8 and 20 d, and the anoxic qPP, ηNO
and qGLY at Kuba 8 and 14 d (qGLY weakly identified). A fit sees only what it
is fitted to: the Kuba 14 d fit, on phosphate, nitrate and PHB, forms glycogen
well above the measured values.

**Sources.** Meijer, S.C.F. (2004). *Theoretical and practical aspects of
modelling activated sludge processes.* PhD thesis, Delft University of
Technology. Smolders, G.J.F., van der Meij, J., van Loosdrecht, M.C.M. &
Heijnen, J.J. (1995a). *Biotechnol. Bioeng.* 47(3), 277–287. Kuba, T.,
Murnleitner, E., van Loosdrecht, M.C.M. & Heijnen, J.J. (1996). *Biotechnol.
Bioeng.* 52(6), 685–695.

## asm2d_chemp and the metal-phosphate models

**Evidence:** not validated. No published measurements of these four models'
chemistry are tested yet.

**Implemented as published?** Partly: on the line where strengite and
Fe(OH)₃ coexist, which the published solubility products and acid constants
give in closed form at 25 °C, the models' phosphate speciation, activity
corrections and equilibrium solve agree with it. This cannot test the
solubility products themselves, which the closed form shares with the models.

```{figure} images/validation/asm2d_chemp_saturation.png
:alt: strengite and Fe(OH)3 saturation indices of asm2d_chemp on the coexistence line against pH
:width: 85%

On the line, both saturation indices are within 0.07 of zero at pH 4–7, the
shift the model's own acid constants give.
```

```{figure} images/validation/precipitation_coexistence.png
:alt: dissolved phosphate against pH on the coexistence line, three precipitation models against the closed form
:width: 85%

The equilibrium model is on the line at pH 4–7, and the kinetic and bounded
models relax onto it at pH 5 and 7, within 0.07 in log P. The bounded model's
solve at pH 5 can stall on some machines (#1660).
```

**Does it describe the data?** Not tested. Measured residual phosphate at
neutral pH is set by adsorption onto hydrous ferric oxide, which these models
do not have (see the [model catalogue](model_catalog.md)).

**Source.** Batstone, D. & Flores-Alsina, X. (2022). *The PCM report.* IWA
Publishing, Table 3.3.

## precipitation_struvite_calcite

**Evidence:** own source data for calcite (the rate constant is Kazadi Mbamba
et al.'s fit to these titrations); benchmark only for struvite (another
program's calculation).

**Implemented as published?** Yes for calcite: at the paper's fitted rate
constant, the calcium over the three titrations is within the 95 % bound of
the paper's own fit. Struvite's solubility matches MINTEQA2's, below.

**Does it describe the data?** The calcium falls at the measured times; the
model takes it to zero where the measurements level off at 0.8–2.4 g/m³.

```{figure} images/validation/precipitation_calcite_titrations.png
:alt: dissolved calcium over three titrations, model against measured
:width: 100%
```

```{figure} images/validation/precipitation_struvite_solubility.png
:alt: struvite conditional solubility product against pH, model against MINTEQA2
:width: 85%

The reference is MINTEQA2 at an ionic strength of 0.1 M without
magnesium-phosphate complexes, the chemistry this model has. The model is
within 0.11 pPs at every pH.
```

**Sources.** Kazadi Mbamba, C., Batstone, D.J., Flores-Alsina, X. & Tait, S.
(2015). *Water Res.* 68, 342–353. Ohlinger, K.N., Young, T.M. & Schroeder, E.D.
(1998). Predicting struvite formation in digestion. *Water Res.* 32(12),
3607–3614.

## wats_sewer

**Evidence:** own source data. The sulfur rate laws and constants come from
these papers.

**Implemented as published?** Checked only through the data below.

**Does it describe the data?** The sulfur processes do, with the constants the
papers give for each wastewater; the carbon processes are not tested.

```{figure} images/validation/wats_sewer_formation.png
:alt: sulfide formation rate against readily degradable COD, model bands against measured
:width: 85%

The formation constant depends on the wastewater; the authors placed this
catchment in their mixed class. At its centre the measured rates average 1.10
of the model's, and every point lies within the published classes. The default
is the domestic class, a third of this catchment's rate.
```

```{figure} images/validation/wats_sewer_oxidation.png
:alt: sulfide over chemical and biofilm oxidation runs, model sets against measured
:width: 100%

Left: the measured sulfide lies between the paper's low- and high-rate sets.
Right: with the heterotrophs' oxygen constant set from the first aeration
cycle, as the paper did (0.89 against the default 4.0), every point lies
within the replicate spread; with the defaults the sulfide stalls at
2.1–2.6 g S/m³.
```

**Sources.** Nielsen, A.H., Vollertsen, J. & Hvitved-Jacobsen, T. (2004).
*Water Sci. Technol.* 50(4), 185–192. Nielsen, A.H., Hvitved-Jacobsen, T. &
Vollertsen, J. (2005). *Water Res.* 39, 4119–4125. Nielsen, A.H.,
Vollertsen, J. & Hvitved-Jacobsen, T. (2006). *Water Environ. Res.* 78(3),
275–283. Nielsen, A.H., Vollertsen, J., Jensen, H.S., Madsen, H.I. &
Hvitved-Jacobsen, T. (2008). *Water Environ. Res.* 80(1), 16–25.

## asm3_2step

**Evidence:** own source data (Kaelin et al., the model's source). The
nitrite-peak case runs the paper's batch-fit reduction factors, as the
paper's own figure does.

**Implemented as published?** Checked only through the data below.

**Does it describe the data?** The growth rates do, within twice Table 5's
scatter. With the paper's batch factors the nitrite peak does too (within
0.7 g N/m³); the default (pilot-plant) factors give a third of it or less.

```{figure} images/validation/asm3_2step_growth_rate.png
:alt: net growth rate of AOB and NOB against temperature, model against measured
:width: 100%

The default AOB sit 1.4–1.5 times above the measured points (about 1.6
standard deviations); the NOB 0.8–0.9 times.
```

```{figure} images/validation/asm3_2step_denitrification.png
:alt: nitrate and nitrite during denitrification, with acetate and without substrate, two parameter sets against measured
:width: 100%

The heterotroph concentration is not given, so it is fitted to the nitrate;
the nitrite, which that fit does not see, is the prediction.
```

**Source.** Kaelin, D., Manser, R., Rieger, L., Eugster, J., Rottermann, K. &
Siegrist, H. (2009). Extension of ASM3 for two-step nitrification and
denitrification and its calibration and validation with batch tests and pilot
scale data. *Water Res.* 43(6), 1680–1692.

## asm3_2step_anammox

**Evidence:** own source data. The stoichiometry is Strous et al.'s (1998)
reconciled one, and the oxygen inhibition constant was set from Strous et
al.'s (1997) panels.

**Implemented as published?** Checked only through the data below.

**Does it describe the data?** Yes: each conversion within two standard
deviations of the measured one, and no measurable nitrite removed at 0.5 % of
air saturation, as measured.

```{figure} images/validation/anammox_conversions.png
:alt: nitrite, nitrate, nitrogen gas and biomass per mole of ammonium, model against measured
:width: 100%

The measured ratios are before the paper's reconciliation; the model's
nitrite ratio, 1.33, is the reconciled one, 1.6 standard deviations above the
measured mean.
```

```{figure} images/validation/anammox_oxygen.png
:alt: nitrite and ammonium in a microaerobic and an anaerobic batch, model against measured
:width: 100%

The activity is fitted to the anaerobic panel B. Fitted to both panels, the
inhibition constant ends on the model's lower bound (0.001 g O₂/m³), with a
95 % upper limit of about 0.0022, the default.
```

**Sources.** Strous, M., Heijnen, J.J., Kuenen, J.G. & Jetten, M.S.M. (1998).
*Appl. Microbiol. Biotechnol.* 50(5), 589–596. Strous, M., van Gerven, E.,
Kuenen, J.G. & Jetten, M.S.M. (1997). *Appl. Environ. Microbiol.* 63(6),
2446–2448.

## asm3_2step_comammox

**Evidence:** own source data. The ammonium affinity is Kits et al.'s.

**Implemented as published?** The apparent K_m matches the paper's, which
shows the constant is on the paper's basis (total ammonium) in the right
units.

**Does it describe the data?** Not the rate: at 37 °C the model oxidizes
ammonium 5.6 times faster than measured, because its temperature correction,
meant for about 10–30 °C, has no optimum.

```{figure} images/validation/comammox_kinetics.png
:alt: ammonium oxidation rate against total ammonium, shipped defaults and a fit against measured
:width: 85%

A calibration check reaches the data as closely as Kits et al.'s own curve
only with µ_CMX at 0.078 /d, below the literature range of 0.15–0.69 /d;
held to that range, it misses by 45 µM/h.
```

**Source.** Kits, K.D., Sedlacek, C.J., Lebedeva, E.V. et al. (2017). Kinetic
analysis of a complete nitrifier reveals an oligotrophic lifestyle. *Nature*
549(7671), 269–272.

## asmn_n2o, asm3_2step_n2o and asm3_2step_n2o_nhx

**Evidence:** own source data for the Pocquet tests, whose data the N₂O
constants were fitted to; independent data, which they miss.

**Implemented as published?** They reproduce Pocquet et al.'s emission
factors with Pocquet's constants: the slope against HNO₂ within 15 % and the
highest-nitrite factor within 20 %. `asmn_n2o`'s ammonia oxidation follows
ASMN's own rate law (process R9), not Pocquet's.

**Does it describe the data?** Only near Pocquet's conditions. At the two
lowest nitrite levels all three give 0.8–1.0 % against 0.12–0.16 % measured,
as Pocquet's own model does.

```{figure} images/validation/n2o_emission_factor.png
:alt: N2O emission factor against HNO2, three models against measured
:width: 85%
```

The models give a third of the measured NO emissions (`asmn_n2o` a fifth).
Fitted to the NO, two constants reach it, but the N₂O then falls about 30 %
short at high nitrite, and freeing more drives them to their bounds:
calibration cannot match the NO and the N₂O together. On independent data the
three models miss (see the [model catalogue](model_catalog.md)):

- Peng et al. (2014), 22.5 °C, DO 0.2–3 g O₂/m³: 2.4–6.4 times below the
  measured 2.4–10.6 %;
- Peng et al. (2015), nitrite 3–50 g N/m³: a third to twice measured, rising
  7–8 times with nitrite against about twice measured;
- Law et al. (2013), 33 °C, nitrite up to 1000 g N/m³: 53–67 % against about
  1 % measured.

Away from Pocquet's conditions, fit the N₂O constants to the plant's own data.

**Source.** Pocquet, M., Wu, Z., Queinnec, I. & Sperandio, M. (2016). A two
pathway model for N₂O emissions by ammonium oxidizing bacteria supported by the
NO/N₂O variation. *Water Res.* 88, 948–959.

The biofilm unit (IWA benchmarks BM1 and BM3, and an analytical solution) and
the plant-wide example models (against the shipped models) are checked too,
not against measurements.
