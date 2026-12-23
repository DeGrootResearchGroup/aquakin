# uv_h2o2

**Verified** rate by rate against Liao & Gurol's radical chemistry, and
against Wols & Hofman-Caris's own simulation. **Validated** on independent
laboratory data (Wols & Hofman-Caris) and on its source data (Liao & Gurol).

Hydroxyl-radical oxidation in UV/H₂O₂ treatment: H₂O₂ photolysis, the radical
chain and carbonate scavenging, with a target compound and lumped background
scavenging. Part of [Verification and validation](model_validation.md).

## What it is for

Removal of a micropollutant by OH radicals in a UV/H₂O₂ reactor. Not for
direct photolysis of the target, which the model does not have.

## Verification

Every process rate and dC/dt of the radical and carbonate reactions agrees with
an independent transcription of Liao & Gurol (1995), written before the model
file was read. Partial: the photolysis and target reactions follow Glaze et al.
(1987), which has not been checked, so only their form is compared with Liao &
Gurol's; the lumped background scavenging is the model's own.

The model also reproduces Wols & Hofman-Caris's (2012) own simulated removal
(their approach C) within the reading error at all three doses. Their
2.7 × 10⁹ M⁻¹ s⁻¹ for OH + H₂O₂ (Table 2) is read as a misprint for the
2.7 × 10⁷ the model uses: their own simulation needs it.

## Validation

### In the literature

Wols & Hofman-Caris (2012) compared their model of the same chemistry with the
measured atrazine removal in a laboratory UV/H₂O₂ reactor.

### In aquakin

- **Independent** data, Wols & Hofman-Caris's atrazine removal: within the
  measured error at 150 and 300 mJ/cm²; at 450 mJ/cm² it removes 6 % more than
  measured, as the paper's own simulation does.
- **Own source** data, Liao & Gurol's n-chlorobutane in a continuous reactor
  with carbonate: a mean error of −8 % for n-chlorobutane (the paper's own
  criterion is below 12 %) and −1.5 % for H₂O₂ (below 5 %), every H₂O₂ point
  within the method's 10 % bias. At 47 mM carbonate the model's n-chlorobutane
  is 0.81 of measured, a point the paper's own model also misses. In pure
  water the H₂O₂ left is 0.59 against 0.61 measured.

```{figure} images/validation/uv_h2o2_oh_removal.png
:alt: OH-radical removal of atrazine against UV dose, model against measured and the paper's own simulation
:width: 85%

The model has no direct photolysis of the target, so the figure compares the
OH part of the removal: with H₂O₂ minus without.
```

```{figure} images/validation/uv_h2o2_carbonate.png
:alt: steady-state n-chlorobutane and H2O2 against the carbonate total, model against measured
:width: 85%
```

## Calibration checks

None.

## Limits

- No direct photolysis of the target.
- Laboratory reactors only.

## Sources

- Glaze, W.H., Kang, J.W. & Chapin, D.H. (1987). *Ozone Sci. Eng.* 9, 335–352.
- Liao, C.-H. & Gurol, M.D. (1995). Chemical oxidation by photolytic
  decomposition of hydrogen peroxide. *Environ. Sci. Technol.* 29(12),
  3007–3014.
- Wols, B.A. & Hofman-Caris, C.H.M. (2012). Modelling micropollutant
  degradation in UV/H₂O₂ systems: Lagrangian versus Eulerian method. *Chem.
  Eng. J.* 210, 289–297.
