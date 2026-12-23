# Model validation

Each shipped model below is compared with published data where any can test
it: measurements where the paper has them, otherwise the paper's own
simulation of the same experiment. One group, the iron-phosphate models, has
no such data yet and is marked not yet validated. The comparisons are the validation tests under
`tests/validation/`, which run on every merge to `main`. The figures are drawn
from those same tests: the same digitized data and the same simulation set-up,
so a figure cannot show a case the tests do not run.

The misses are shown as plainly as the agreements. Each entry says what the
test asserts, and what it does not because the model misses.

How to read the figures:

- **Measured data** are black markers, with their error bars where the source
  gives a scatter or the reading error matters. A paper's own simulation,
  where that is the reference, is a grey open marker.
- **The shipped defaults** are a solid blue line.
- **A paper's own parameter set**, where the case runs it, is a dashed orange
  line. The model is the paper's; only the constants are its.
- **A calibration check** is a dotted green line. It is a fit to the same data
  the figure shows, so it validates nothing. It tells a miss that a constant
  explains (the fit reaches the data with values in their published ranges)
  from one that the model's structure explains (it does not, or only with a
  constant on a bound). Each fitted value is given with its standard error.

The source of each figure's data is printed under it. The models themselves
are described in the [model catalogue](model_catalog.md).

## uv_h2o2

**Validated:** the hydroxyl-radical removal of atrazine in a collimated-beam
batch (Wols & Hofman-Caris 2012, Fig. 1), and the radical chemistry the OH
leaves behind in a UV/H₂O₂ CSTR with carbonate (Liao & Gurol 1995, Fig. 4) and
in pure water (their Fig. 2).

```{figure} images/validation/uv_h2o2_oh_removal.png
:alt: OH-radical removal of atrazine against UV dose, model against measured and the paper's own simulation
:width: 85%

The model has no direct photolysis of the target, so the figure compares the
OH part of the removal: with H₂O₂ minus without. Asserted: within the reading
error of the paper's own simulation at all three doses, and within the
measured error bars at 150 and 300 mJ/cm². At 450 mJ/cm² the model, like the
paper's own simulation, removes more than measured.
```

```{figure} images/validation/uv_h2o2_carbonate.png
:alt: steady-state n-chlorobutane and H2O2 against the carbonate total, model against measured
:width: 85%

Asserted: the paper's own verification criterion, a mean relative error below
12 % for n-chlorobutane and 5 % for H₂O₂ (the model gives −8 % and −1.5 %),
and every H₂O₂ point within the method's 10 % bias. In pure water at the same
photon dose the H₂O₂ left is within that bias of the Fig. 2 line (0.59
against 0.61).
```

**Gaps.** Table 2 of Wols & Hofman-Caris lists 2.7 × 10⁹ M⁻¹ s⁻¹ for OH + H₂O₂,
100 times the value the model uses; it is read as a misprint, since with it the
paper's own simulation would show a hundredth of its plotted removal. At
47 mM carbonate the model's n-chlorobutane is 0.81 of measured, a point the
paper's own model also misses.

**Sources.** Wols, B.A. & Hofman-Caris, C.H.M. (2012). Modelling micropollutant
degradation in UV/H₂O₂ systems: Lagrangian versus Eulerian method. *Chem. Eng.
J.* 210, 289–297. Liao, C.-H. & Gurol, M.D. (1995). Chemical oxidation by
photolytic decomposition of hydrogen peroxide. *Environ. Sci. Technol.* 29(12),
3007–3014.

## ozone_bromate

**Validated:** the steady-state ozone decay in bromide and hypobromite
solutions at pH 5.2–8.5 (Haag & Hoigné 1983, Table I), and bromate against
ozone exposure with the OH radicals scavenged and with them active (von Gunten
& Hoigné 1994, Fig. 10).

```{figure} images/validation/ozone_bromate_ozone_decay.png
:alt: steady-state ozone decay constant against pH, model against measured
:width: 85%

Asserted: every row within 0.6–1.15 of the measured k_ss and the median within
0.8–1.05 (the model gives 0.69–1.00, median 0.86). The paper gives its rate
constant to ±20 %, and neighbouring rows scatter about as much. The model
under-predicts throughout, most at pH 5.5–6.7 (0.69–0.76).
```

```{figure} images/validation/ozone_bromate_bromate.png
:alt: bromate against ozone exposure, two runs, model against measured
:width: 100%

Asserted: each point within 0.8–1.4 of measured and the median within 0.9–1.3.
The model gives 1.04–1.27 (median 1.14) with the OH radicals scavenged, at
the paper's pKa of HOBr of 9, and 0.90–1.02 (median 0.95) with them active
and the carbonate radicals they make.
```

```{figure} images/validation/ozone_bromate_haag_calibration.png
:alt: bromate and HOBr against time, shipped defaults and a fitted k_red against measured
:width: 100%

Calibration check (Haag & Hoigné 1983, Fig. 4). The shipped k_red of 330
gives 0.89–1.28 of the measured bromate. Fitted to the bromate within the
spread of Haag & Hoigné's own Table I (280–430), k_red goes to 429, the top of
that spread, and the run then holds 10–14 µM more HOBr than measured. The
measured run loses about 17 µM more HOBr than its bromate accounts for, so no
parameter set fits both: the miss is in the data's bromine balance.
```

**Gaps.** With the carbonate counted as a pure OH sink instead of as carbonate
radicals, the scavenged run's bromate rises to 1.18–1.57 of measured. The
likely cause is superoxide from the tert-butanol's peroxyl radicals, which the
model does not have.

**Sources.** Haag, W.R. & Hoigné, J. (1983). Ozonation of bromide-containing
waters: kinetics of formation of hypobromous acid and bromate. *Environ. Sci.
Technol.* 17(5), 261–267. von Gunten, U. & Hoigné, J. (1994). Bromate formation
during ozonation of bromide-containing waters: interaction of ozone and
hydroxyl radical reactions. *Environ. Sci. Technol.* 28(7), 1234–1242.

## asm3

**Validated:** the oxygen uptake and denitrification rates of three batch
tests of Swiss municipal sludge, with the parameter set Koch et al. (2000)
calibrated (their Table 3). The shipped defaults are Gujer et al.'s (1999).

```{figure} images/validation/asm3_koch_batch.png
:alt: oxygen uptake and denitrification rates of three batch tests, Koch's Table 3 and the shipped defaults against measured
:width: 100%

The paper does not publish the biomass and slowly degradable COD of each
mixture (or the dose of Fig. 5), so they are fitted to each test, as the
authors did. Asserted, with Table 3: the RMS misfit within 1.5 times the
scatter of the points about the authors' own curve (Table 3 gives 0.7–1.2
times). The shipped Gujer defaults give 2.8–4.2 times, with fitted biomass
more than the sludge could hold.
```

```{figure} images/validation/asm3_koch_calibration.png
:alt: oxygen uptake of three acetate and fermentation-product tests, fitted kinetics against measured
:width: 100%

Calibration checks on Figs 2 and 3, which Table 3 misses (6.9 and 12.5 times
the authors' scatter on Fig. 2; on Fig. 3 its storage plateau is 45 % high).
qSTO, µH and KS are fitted within the published 20 °C range, halved and
doubled. Fig. 2 left: qSTO alone reaches it (1.10 times), 3.0 /d at 15 °C.
Fig. 2 right: all three (0.24 times), qSTO 3.5 /d. The two imply different
temperature coefficients for qSTO (0.10 and 0.073). Fig. 3: the three reach
it only with µH on its lower bound, so that miss is not parametric.
```

**Gaps.** Koch et al.'s Fig. 1 (endogenous decay over 7 d) is not tested: its
slowly degradable COD is not published, and its scatter is as large as its
signal.

**Source.** Koch, G., Kühni, M., Gujer, W. & Siegrist, H. (2000). Calibration
and validation of activated sludge model no. 3 for Swiss municipal wastewater.
*Water Res.* 34(14), 3580–3590.

## asm3_biop

**Calibration check only.** The shipped model carries Rieger et al.'s (2001)
own PAO constants, and it misses their anaerobic phase.

```{figure} images/validation/asm3_biop_anaerobic.png
:alt: phosphate and filtered COD in the anaerobic phase, shipped defaults and two fits against measured
:width: 100%

With the shipped defaults the phosphate release runs at 460 g P/m³/d at
20 °C against about 240 measured, and the misfit is 5.8 times the authors'
scatter for phosphate and 11.6 times for filtered COD. Fitting qPHA alone
(2.98 ± 0.08 /d, ASM2d's value) reaches the filtered COD (1.35 times) but
leaves the phosphate 1.65 times. qPHA, YPO4 and KSS_PAO together reach both
only with KSS_PAO on its upper bound. The batch temperature is not reported,
and the levelling-off by 0.25 d points to a state the paper does not give or a
process the model lacks.
```

**Gaps.** The aerobic and anoxic uptake phases are not tested: across the
unreported heterotroph biomass, slowly degradable COD and temperature, their
misfit ranges from −7 to +25 g P/m³.

**Source.** Rieger, L., Koch, G., Kühni, M., Gujer, W. & Siegrist, H. (2001).
The EAWAG Bio-P module for activated sludge model No. 3. *Water Res.* 35(16),
3887–3903.

## asm3_2step

**Validated:** the net growth rates of the nitrite and nitrate oxidizers
against temperature (Kaelin et al. 2009, Fig. 3), and the nitrite peak during
denitrification (their Fig. 4), the model's own source.

```{figure} images/validation/asm3_2step_growth_rate.png
:alt: net growth rate of AOB and NOB against temperature, model against measured
:width: 100%

Asserted: within twice the relative standard deviation of Table 5, plus the
reading error, at every temperature. The shipped AOB sit 1.4–1.5 times above
the measured points (about 1.6 s.d.), at the highest growth rate the aerated
batch can reach.
```

```{figure} images/validation/asm3_2step_denitrification.png
:alt: nitrate and nitrite during denitrification, with acetate and without substrate, two parameter sets against measured
:width: 100%

The heterotroph concentration is not given, so it is fitted to the nitrate of
each panel; the nitrite, which the fit does not see, is the prediction.
Asserted with the paper's batch-fit reduction factors (the set the paper's
Fig. 4 uses): the nitrite peak within 0.7 g N/m³, at the same sample or the
next. With the shipped (pilot-plant) factors the peak is 1.53 against 4.50
with acetate and 0.51 against 2.51 without substrate.
```

**Source.** Kaelin, D., Manser, R., Rieger, L., Eugster, J., Rottermann, K. &
Siegrist, H. (2009). Extension of ASM3 for two-step nitrification and
denitrification and its calibration and validation with batch tests and pilot
scale data. *Water Res.* 43(6), 1680–1692.

## asm3_2step_anammox

**Validated:** the conversions of an anammox enrichment per mole of ammonium
(Strous et al. 1998, Table 3), and the inhibition of anammox by oxygen (Strous
et al. 1997, Fig. 2).

```{figure} images/validation/anammox_conversions.png
:alt: nitrite, nitrate, nitrogen gas and biomass per mole of ammonium, model against measured
:width: 100%

Asserted: each ratio within two standard deviations of the measured one,
before the paper's reconciliation. The shipped stoichiometry was taken from
the reconciled values, so this is partly circular; its nitrite ratio, 1.33,
is 1.6 s.d. above the measured mean.
```

```{figure} images/validation/anammox_oxygen.png
:alt: nitrite and ammonium in a microaerobic and an anaerobic batch, model against measured
:width: 100%

The activity is fitted to the anaerobic panel B, where no oxygen is present.
Asserted: with it, the shipped model removes less nitrite in panel A's 4.5 h
than 0.02 mM, as Strous et al. measured none, and consumes panel B's nitrite
to within that. A calibration check fits the inhibition constant to both
panels: it ends on the model's lower bound, 0.001 g O₂/m³, with a 95 % upper
limit of about 0.0022, the value the model ships.
```

**Sources.** Strous, M., Heijnen, J.J., Kuenen, J.G. & Jetten, M.S.M. (1998).
The sequencing batch reactor as a powerful tool for the study of slowly
growing anaerobic ammonium-oxidizing microorganisms. *Appl. Microbiol.
Biotechnol.* 50(5), 589–596. Strous, M., van Gerven, E., Kuenen, J.G. & Jetten,
M.S.M. (1997). Effects of aerobic and microaerobic conditions on anaerobic
ammonium-oxidizing (anammox) sludge. *Appl. Environ. Microbiol.* 63(6),
2446–2448.

## asm3_2step_comammox

**Validated:** the apparent ammonium affinity of *Nitrospira inopinata* at
37 °C (Kits et al. 2017, Fig. 1a).

```{figure} images/validation/comammox_kinetics.png
:alt: ammonium oxidation rate against total ammonium, shipped defaults and a fit against measured
:width: 85%

Asserted: the Michaelis-Menten K_m of the shipped model's initial rates
within two s.d. of the measured 0.84 ± 0.17 µM. Not asserted: the maximum
rate. At 37 °C the shipped model oxidizes ammonium 5.6 times faster than
measured, because its temperature correction, meant for about 10–30 °C, has no
optimum. A calibration check reaches the data as closely as Kits et al.'s
own curve only with µ_CMX at 0.078 /d, below the literature range of
0.15–0.69 /d; held to that range, the fit misses by a residual s.d. of
45 µM/h.
```

**Source.** Kits, K.D., Sedlacek, C.J., Lebedeva, E.V. et al. (2017). Kinetic
analysis of a complete nitrifier reveals an oligotrophic lifestyle. *Nature*
549(7671), 269–272.

## asm2d

**Validated:** the plain-ASM2d steady states of the BSM1-P benchmark plant at
three waste-sludge flows, with the paper's 15 °C rate constants (Gernaey &
Jørgensen 2004, Fig. 5 and Table 3). The reference is the paper's
simulation, not measurements.

```{figure} images/validation/asm2d_bsm1p.png
:alt: effluent suspended solids, ammonium and phosphate against waste sludge flow, model against the paper's simulation
:width: 100%

Asserted: the effluent suspended solids within 2 px of the paper's stars.
Not asserted: the effluent ammonium is 11–13 % high and the phosphate 1.9–7.6 %
low. The ammonium sits near the nitrifiers' washout, where a 3 % change in
their growth rate moves it by 9 %, so small differences between the two
implementations are amplified there.
```

**Gaps.** Brun et al. (2002), the other published ASM2d plant study, cannot be
compared fairly: its influent dynamics were built from patterns recorded
outside the study period and fitted to the plant, and its model is a modified
ASM2d.

**Source.** Gernaey, K.V. & Jørgensen, S.B. (2004). Benchmarking combined
biological phosphorus and nitrogen removal wastewater treatment processes.
*Control Eng. Pract.* 12(3), 357–373.

## asm2d_tud

**Validated:** laboratory SBR cycles of PAO enrichments: Smolders et al.'s
anaerobic/aerobic cycles at sludge ages of 5, 8 and 20 d (1995a), and Kuba et
al.'s anaerobic/anoxic cycles at 8 and 14 d (1996), as Meijer (2004)
replots them. The model's equations and constants are Meijer's (Tables 6–7).

```{figure} images/validation/asm2d_tud_smolders.png
:alt: acetate, phosphate, PHB, glycogen and ammonium over Smolders' cycles at three sludge ages, three parameter sets against measured
:width: 100%
```

```{figure} images/validation/asm2d_tud_kuba.png
:alt: acetate, phosphate, PHB, glycogen and nitrate over Kuba's cycles at two sludge ages, three parameter sets against measured
:width: 100%

Kuba's temperature is known only within 20–25 °C, so the model runs at both,
shaded between; a check passes at either. The curves start after the 10 min
fill.
```

Asserted with the shipped defaults (a plateau within 10 %, a profile's RMS
deviation within 10 % of its plateau, glycogen within 50 %, the scatter of
these data): the anaerobic PHB plateau in every cycle; the phosphate release
at Kuba 8 and 14 d and Smolders 5 d; the acetate uptake at Smolders 8 d; the
poly-P at Kuba 14 d and Smolders 8 d; the glycogen consumption and formation
at Kuba 8 and 14 d and Smolders 5 and 8 d; the phosphate uptake at Smolders
20 d and Kuba 14 d; and the PHB consumption at Kuba 8 and 14 d and Smolders 5
and 20 d.
Kuba's acetate uptake matches with the lab-scale rate and half-saturation
Meijer used for these reactors (dashed; 4.0 % and 4.6 %).

**Misses, with the shipped defaults:**

- the acetate uptake runs ahead of the measured one (RMS 15–29 % of the
  acetate fed), except at Smolders 8 d;
- after the phosphate is taken up, the aerobic PHB consumption slows too
  early (Smolders 8 d: 18 % of the plateau), and the modelled ammonium rises
  where the measured one falls;
- the anaerobic phosphate release at Smolders 8 and 20 d is 10 % and 14 %
  below the plateau, since the model releases 0.35 g P/g COD per acetate
  (Meijer's value at pH 7) where Smolders measured 0.43;
- the aerobic phosphate uptake at Smolders 5 and 8 d (15 % and 11 %), the
  anoxic phosphate at Kuba 8 d (31 g P/m³ left against 1.0 measured) and the
  anoxic nitrate (its peak 9.9 against 16.6 g N/m³ at 8 d).

**Calibration checks** (dotted) fit a few of the model's own rate constants
within their literature ranges, and every case reaches the data with every
value in range and off its bounds: the acetate uptake rate qAc at Smolders 5
and 20 d (4.73 ± 0.04 and 5.60 ± 0.04 /d), the aerobic qPHA, qGLY and qPP at
Smolders 5, 8 and 20 d, and the anoxic qPP, ηNO and qGLY at Kuba 8 and 14 d
(qGLY is weakly identified). So every miss with the shipped defaults is one of
constants, not of structure. The fits see only the channels they are fitted
to: the Kuba 14 d fit, on phosphate, nitrate and PHB, forms glycogen well
above the measured values.

**Sources.** Meijer, S.C.F. (2004). *Theoretical and practical aspects of
modelling activated sludge processes.* PhD thesis, Delft University of
Technology. Smolders, G.J.F., van der Meij, J., van Loosdrecht, M.C.M. &
Heijnen, J.J. (1995a). A structured metabolic model for anaerobic and aerobic
stoichiometry and kinetics of the biological phosphorus removal process.
*Biotechnol. Bioeng.* 47(3), 277–287. Kuba, T., Murnleitner, E., van
Loosdrecht, M.C.M. & Heijnen, J.J. (1996). A metabolic model for biological
phosphorus removal by denitrifying organisms. *Biotechnol. Bioeng.* 52(6),
685–695.

## asm2d_chemp and the metal-phosphate models

**Not yet validated.** No published measurements of these four models'
chemistry are tested yet. What the check below does show: on the line where
strengite and Fe(OH)₃ coexist, which the published solubility products and acid
constants give in closed form at 25 °C, the models' phosphate speciation,
activity corrections and equilibrium solve agree with that closed form. It
cannot test the two solubility products, which the closed form shares with the
models, so it is a consistency check, not a validation.

```{figure} images/validation/asm2d_chemp_saturation.png
:alt: strengite and Fe(OH)3 saturation indices of asm2d_chemp on the coexistence line against pH
:width: 85%

Asserted: on the line, both saturation indices within 0.07 of zero at pH 4–7,
the shift the model's own acid constants give against the published ones.
```

```{figure} images/validation/precipitation_coexistence.png
:alt: dissolved phosphate against pH on the coexistence line, three precipitation models against the closed form
:width: 85%

Asserted: the equilibrium model on the line at pH 4–7, and the kinetic and
bounded models relaxing onto it at pH 5 and 7, within 0.07 in log P. The
bounded model's solve at pH 5 can stall on some machines (#1660).
```

**Gaps.** None of this validates chemical phosphorus removal. Measured residual
phosphate at neutral pH is set by adsorption onto hydrous ferric oxide, which
these models do not have (see the [model catalogue](model_catalog.md)).

**Source.** Batstone, D. & Flores-Alsina, X. (2022). *The PCM report.* IWA
Publishing, Table 3.3.

## precipitation_struvite_calcite

**Validated:** calcite precipitation in three pH titrations (Kazadi Mbamba et
al. 2015, Fig. 1), and the conditional solubility of struvite against pH
(Ohlinger et al. 1998, Fig. 3).

```{figure} images/validation/precipitation_calcite_titrations.png
:alt: dissolved calcium over three titrations, model against measured
:width: 100%

Asserted: the calcium RSS over the three titrations within the 95 % bound of
the paper's own fit, at the shipped rate constant, which is the paper's
fitted value (3.6 /d). Not asserted: the model takes the calcium to zero
where the measurements level off at 0.8–2.4 g/m³.
```

```{figure} images/validation/precipitation_struvite_solubility.png
:alt: struvite conditional solubility product against pH, model against MINTEQA2
:width: 85%

The reference is MINTEQA2 at an ionic strength of 0.1 M without
magnesium-phosphate complexes, the chemistry this model has. Asserted: within
0.11 pPs at every pH (the reading, the stated uncertainty of pKso and the
difference in the phosphate pKa3).
```

**Sources.** Kazadi Mbamba, C., Batstone, D.J., Flores-Alsina, X. & Tait, S.
(2015). *Water Res.* 68, 342–353. Ohlinger, K.N., Young, T.M. & Schroeder, E.D.
(1998). Predicting struvite formation in digestion. *Water Res.* 32(12),
3607–3614.

## wats_sewer

**Validated:** the three sulfur processes: sulfide formation in a force main
(Nielsen et al. 2008), chemical oxidation in sterilized wastewater (Nielsen et
al. 2006, with the rate sets of 2004), and oxidation by a sewer biofilm
(Nielsen et al. 2005).

```{figure} images/validation/wats_sewer_formation.png
:alt: sulfide formation rate against readily degradable COD, model bands against measured
:width: 85%

The rate constant depends on the wastewater; the authors placed this catchment
in the mixed class. Asserted, at the class centre: the geometric mean of
measured over modelled inside the class, and every point between the model at
the lowest and highest published classes. The shipped constant is the
domestic class centre, and predicts a third of this catchment's rate.
```

```{figure} images/validation/wats_sewer_oxidation.png
:alt: sulfide over chemical and biofilm oxidation runs, model sets against measured
:width: 100%

Left, asserted: the measured sulfide lies between the low-rate and high-rate
sets wherever the high-rate run still has oxygen, and the first oxygen pulse
runs out when measured. Right: with the heterotrophic oxygen constant set
from the first aeration cycle as the paper did (0.89, against the shipped 4.0),
every point lies within the replicate spread of the biofilm constant
(asserted). With the shipped defaults the heterotrophs take the oxygen first
and the sulfide stalls at 2.1–2.6 g S/m³.
```

**Gaps.** The heterotrophic carbon processes are not validated: the data that
would test them are not held.

**Sources.** Nielsen, A.H., Vollertsen, J. & Hvitved-Jacobsen, T. (2004).
*Water Sci. Technol.* 50(4), 185–192. Nielsen, A.H., Hvitved-Jacobsen, T. &
Vollertsen, J. (2005). *Water Res.* 39, 4119–4125. Nielsen, A.H.,
Vollertsen, J. & Hvitved-Jacobsen, T. (2006). *Water Environ. Res.* 78(3),
275–283. Nielsen, A.H., Vollertsen, J., Jensen, H.S., Madsen, H.I. &
Hvitved-Jacobsen, T. (2008). *Water Environ. Res.* 80(1), 16–25.

## asmn_n2o, asm3_2step_n2o and asm3_2step_n2o_nhx

**Calibration check only.** The N₂O constants of all three models (the
nitrifier-denitrification and NN-pathway factors and their affinities) are
Pocquet et al.'s (2016, Table 5), fitted to the batch tests of their Table 1.
Reproducing those tests therefore checks the implementation, not the
constants. `asmn_n2o`'s ammonia oxidation follows ASMN's own rate law
(process R9), not Pocquet's.

```{figure} images/validation/n2o_emission_factor.png
:alt: N2O emission factor against HNO2, three models against measured
:width: 85%

Asserted: the emission factor rises with HNO₂ at the measured slope (within
15 %) and matches the measurement at the highest nitrite (within 20 %). Not
asserted: at the two lowest nitrite levels all three models give 0.8–1.0 %
against 0.12–0.16 % measured, as the paper's own model does.
```

The models give NO emission factors of about a third of the measured 0.069 %
(`asmn_n2o` about a fifth, 0.015 %). Fitted to the NO, the HAO affinity for NO
and the nitrifier-denitrification factor reach it, but the N₂O then falls
about 30 % short at high nitrite, and freeing more constants drives them to
their bounds: the models cannot match the NO and the N₂O together with
constants in range.

**Independent data: the constants miss.** Run at each paper's measured
conditions, the three models give the same emission factors, and all miss
(see the [model catalogue](model_catalog.md)):

- Peng et al. (2014), 22.5 °C, pH 7.5, DO 0.2–3 g O₂/m³: 2.4–6.4 times below
  the measured 2.4–10.6 %, and the modelled N₂O falls as DO rises where the
  measured one plateaus;
- Peng et al. (2015), nitrite 3–50 g N/m³: from a third to twice the measured
  factors, rising 7–8 times with nitrite against about twice measured;
- Law et al. (2013), an enriched AOB culture at 33 °C and nitrite up to
  1000 g N/m³: 53–67 % against about 1 % measured.

So the N₂O predictions are supported only near Pocquet's conditions; elsewhere,
fit the N₂O constants to the plant's own data.

**Source.** Pocquet, M., Wu, Z., Queinnec, I. & Sperandio, M. (2016). A two
pathway model for N₂O emissions by ammonium oxidizing bacteria supported by the
NO/N₂O variation. *Water Res.* 88, 948–959.

## Checked against benchmarks, not measurements

These tests compare the models with a benchmark's reference implementation or
with an analytical solution, not with published measurements, so they have no
figure here:

- `asm1` and `adm1`: the IWA BSM1 and BSM2 plants (steady states, the
  dry-weather week, the closed loop, the digester, the primary clarifier and
  the Takács settler) against the benchmarks' published reference values.
- The biofilm unit: the IWA biofilm benchmarks BM1 and BM3, and an analytical
  solution.
- `asm1_ammonia_limitation` against `asm1` on BSM1, and the plant-wide example
  models against the shipped ones or a reference implementation of their
  source.
