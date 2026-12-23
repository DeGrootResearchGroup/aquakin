# Validation: activated sludge

How each shipped model of this family compares with published data. The
evidence levels, the summary tables and how to read the figures are on
[Model validation](model_validation.md).

## asm1

**Evidence:** benchmark only. It is compared with the IWA benchmark plants'
published reference results, not with measurements, so it has no figure here.

**Implemented as published?** Yes, to the benchmarks' own precision:

- BSM1: the open-loop dry-weather week's flow-weighted effluent within 0.05 %
  of every published average, the aeration and pumping energy to every
  published digit, and the sludge production within 0.18 %; the closed-loop
  steady state within 0.01 % in every tank.
- BSM2 (with `adm1` as the digester): every key activated-sludge state within
  1 %, the agreement the benchmark's own ring-test simulators reach.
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

**Implemented as published?** Yes. Every process rate, stoichiometric
coefficient and species' dC/dt agrees to round-off with an independent
transcription of ASM3 (Gujer et al. 1999, as corrected in Henze et al. 2000),
at 10, 15 and 20 °C and at states where every switching function is away from
0 and 1; six planted errors that conserve COD and nitrogen each fail that
comparison. Koch's set also reproduces Koch's batch tests.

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

**Sources.** Koch, G., Kühni, M., Gujer, W. & Siegrist, H. (2000). Calibration
and validation of activated sludge model no. 3 for Swiss municipal wastewater.
*Water Res.* 34(14), 3580–3590. Gujer, W., Henze, M., Mino, T. & van
Loosdrecht, M. (1999). Activated Sludge Model No. 3. *Water Sci. Technol.*
39(1), 183–193. Henze, M., Gujer, W., Mino, T. & van Loosdrecht, M. (2000).
*Activated Sludge Models ASM1, ASM2, ASM2d and ASM3.* IWA Scientific and
Technical Report No. 9.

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

In Makinia et al.'s (2005) batch tests, the specific nitrification rate rises
with temperature from 10 to 20 °C as measured (slope 0.108–0.109 /K against
0.107 ± 0.015); its absolute value is undetermined, because the batch DO is not
stated. Of the two nitrate-uptake tests, one is within 20 % but cannot detect
too fast a rate, and the other is undetermined.

A whole-plant check (Rieger's Tüffenwies pilot, Fig. 10) put 3 of 9 tank means
inside bands set beforehand; it is not used as evidence: only the average
influent is tabulated and the result flips with the wastage flow (#1630).

**Sources.** Rieger, L., Koch, G., Kühni, M., Gujer, W. & Siegrist, H. (2001).
The EAWAG Bio-P module for activated sludge model No. 3. *Water Res.* 35(16),
3887–3903. Makinia, J., Rosenwinkel, K.-H. & Spering, V. (2005). Long-term
simulation of the activated sludge process at the Hanover-Gümmerwald pilot
WWTP. *Water Res.* 39(8), 1489–1502.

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
