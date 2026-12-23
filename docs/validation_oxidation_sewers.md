# Validation: oxidation chemistry and sewers

How each shipped model of this family compares with published data. The
evidence levels, the summary tables and how to read the figures are on
[Model validation](model_validation.md).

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

**Does it describe the data?** Mostly within the papers' own uncertainty
(±20 % on the rate constants). The ozone decay is under-predicted throughout,
and outside that uncertainty at pH 5.5–6.7 (0.69–0.76 of measured).

```{figure} images/validation/ozone_bromate_ozone_decay.png
:alt: steady-state ozone decay constant against pH, model against measured
:width: 85%

Every row is within 0.69–1.00 of the measured decay constant (median 0.86),
0.69–0.76 at pH 5.5–6.7.
```

```{figure} images/validation/ozone_bromate_bromate.png
:alt: bromate against ozone exposure, two runs, model against measured
:width: 100%

Bromate is 1.04–1.27 of measured (median 1.14) with the OH radicals scavenged,
and 0.90–1.02 (median 0.95) with them active and the carbonate radicals they
make. Counted as a pure OH sink instead, the carbonate raises the scavenged
run to 1.18–1.57: probably the superoxide that the scavenger's radicals make,
which the model does not have.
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
