# wats_sewer

**Verified in part**: rate by rate against the WATS book's process matrices,
with named departures; its pH, from the model's own charge balance, is not
checked. **Validated** on the sulfur processes' source data, and on two
independent checks of its heterotrophic carbon processes; other carbon checks
are calibration checks or misses.

The WATS sewer process model (Hvitved-Jacobsen et al. 2013): the carbon cycle
of heterotrophic biomass in wastewater and biofilm, with sulfide formation and
its chemical and biological oxidation. Part of
[Verification and validation](model_validation.md).

## What it is for

Sulfide formation and oxidation in sewers, and the wastewater's organic matter
in transit. Of the carbon processes, only the biofilm's order in oxygen and the
recovery after an anaerobic period are tested against independent data.

## Verification

Every process rate, stoichiometric coefficient and dC/dt agrees with a
transcription of Hvitved-Jacobsen et al. (2013, Tables 9.1–9.4 and the
equations they cite), at 12, 20 and 25 °C. The transcription was written by a
session that had already read the model file, so it is not blind; each of its
terms cites the book's equation. Named departures:

- no anaerobic decay (the book gives it no value and applies it only after
  long anaerobic exposure);
- the anoxic constants tied to the aerobic ones, as the book's Eqs 5.28–5.31
  allow, with one anoxic yield for water and biofilm;
- the fractional powers and the |pH − pH_opt| written so that their
  derivatives stay finite at zero;
- the pH taken from the model's own charge balance, which is not checked
  here.

## Validation

### In the literature

Nielsen et al. (2008) simulated sulfide formation in a force main and its loss
in the gravity sewer downstream with the WATS model, against a field study,
with one parameter set taken from their laboratory studies. Hvitved-Jacobsen et
al. (2013, chapter 10) use a 5.2 km intercepting gravity sewer between
Dronninglund and Asaa (Denmark) for the calibration and verification of the
WATS model's carbon cycle.

### In aquakin

**Sulfur, on own source data** (the rate laws and constants come from these
papers), with the constants the papers give for each wastewater:

```{figure} images/validation/wats_sewer_formation.png
:alt: sulfide formation rate against readily degradable COD, model bands against measured
:width: 85%

Nielsen et al. (2008): the formation constant depends on the wastewater; the
authors placed this catchment in their mixed class. At its centre the measured
rates average 1.10 of the model's, and every point lies within the published
classes. The default is the domestic class, a third of this catchment's rate.
```

```{figure} images/validation/wats_sewer_oxidation.png
:alt: sulfide over chemical and biofilm oxidation runs, model sets against measured
:width: 100%

Left (Nielsen et al. 2006): the measured sulfide lies between the paper's
low- and high-rate sets. Right (Nielsen et al. 2005): with the heterotrophs'
oxygen constant set from the first aeration cycle, as the paper did (0.89
against the default 4.0), every point lies within the replicate spread; with
the defaults the sulfide stalls at 2.1–2.6 g S/m³.
```

**Carbon, on independent data:**

- the biofilm's oxygen uptake (Bjerre et al. 1998, in Hvitved-Jacobsen et al.
  2013, Table 5.2): the model's half order in dissolved oxygen lies within the
  measured 0.35–0.53; its magnitude at 20 °C is 1.3–2.4 times the measured
  rates, which give no temperature;
- after a 5 h anaerobic period (Tanaka & Hvitved-Jacobsen 1998, in
  Hvitved-Jacobsen et al. 2013, Example 10.3), the heterotrophs resume at the
  oxygen uptake rate they left, as measured.

## Calibration checks

- Acetate spikes (Vollertsen & Hvitved-Jacobsen 1999): with each run's own
  published constants, the oxygen taken up matches; the shipped yield (0.55,
  within the book's range) takes up 1.24 times the measured oxygen.
- Raw-wastewater oxygen uptake curves (Nielsen & Vollertsen 2021): with the
  COD fractions and biomass fitted per run, the biomass lies within the
  authors' own determination, but the shape is not reached: the measured
  uptake rises almost linearly for 5–8 h where the model grows exponentially,
  overshooting the peaks by about a quarter.
- The book's own example curves (Hvitved-Jacobsen et al. 2013, Fig. 3.11),
  with the COD fractions printed on them: with the shipped kinetics the slow
  tail of (b) is reached (within the reading), but the peaks are missed, by 18
  and 8.5 times the reading error. Growth and both hydrolysis rates fitted
  inside their literature ranges stay off their bounds and bring that to 5.3
  and 6.0 times, still short of the reading.

```{figure} images/validation/wats_sewer_carbon_spikes.png
:alt: oxygen uptake rate after six acetate doses, each run's published constants and the shipped defaults against measured
:width: 100%

The six acetate spikes, each model run starting from the biomass that best
fits the measured rise; grey is the measured rate before the dose.
```

```{figure} images/validation/wats_sewer_carbon_respirometry.png
:alt: oxygen uptake of three raw wastewaters and the book's two example curves, shipped kinetics and a fit against measured
:width: 100%

Top: the shipped kinetics with each curve's initial COD pools fitted; the
model grows exponentially and stops abruptly where the measured rate rises
almost linearly. Bottom: the book's curves with their printed COD fractions.
```

## Limits

- The default formation constant is the domestic class; set it for the
  wastewater.
- Of the carbon processes, the uptake curves' shape is missed; only two
  features are validated.

## Sources

- Hvitved-Jacobsen, T., Vollertsen, J. & Nielsen, A.H. (2013). *Sewer
  Processes: Microbial and Chemical Process Engineering of Sewer Networks*, 2nd
  ed. CRC Press.
- Nielsen, A.H., Vollertsen, J. & Hvitved-Jacobsen, T. (2004). Chemical sulfide
  oxidation of wastewater – effects of pH and temperature. *Water Sci.
  Technol.* 50(4), 185–192.
- Nielsen, A.H., Hvitved-Jacobsen, T. & Vollertsen, J. (2005). Kinetics and
  stoichiometry of sulfide oxidation by sewer biofilms. *Water Res.* 39,
  4119–4125.
- Nielsen, A.H., Vollertsen, J. & Hvitved-Jacobsen, T. (2006). Kinetics and
  stoichiometry of aerobic sulfide oxidation in wastewater from sewers: effects
  of pH and temperature. *Water Environ. Res.* 78(3), 275–283.
- Nielsen, A.H., Vollertsen, J., Jensen, H.S., Madsen, H.I. & Hvitved-Jacobsen,
  T. (2008). Aerobic and anaerobic transformations of sulfide in a sewer system
  – field study and model simulations. *Water Environ. Res.* 80(1), 16–25.
- Nielsen, A.H. & Vollertsen, J. (2021). Model parameters for aerobic
  biological sulfide oxidation in sewer wastewater. *Water* 13(7), 981.
- Vollertsen, J. & Hvitved-Jacobsen, T. (1999). Stoichiometric and kinetic
  model parameters for microbial transformations of suspended solids in
  combined sewer systems. *Water Res.* 33(14), 3127–3141.
