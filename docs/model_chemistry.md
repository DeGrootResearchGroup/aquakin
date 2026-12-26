# pH, precipitation and dissolved gases

Three optional blocks of a model file add chemistry beyond the reactions:
a pH computed from the state, minerals that precipitate and dissolve, and
species that are dissolved gases. The other keys are in
[YAML model format](model_format.md).

## pH and precipitation

Two blocks add aqueous chemistry that is solved from the state as it changes,
rather than supplied as a fixed condition.

**`speciation:`** computes the pH from a charge balance on every evaluation of
the rates and provides it as a condition field (named `pH` unless `field:` says
otherwise), so `{pH}`, `pH_switch` and `pH_inhibit` follow the chemistry. You
map your species onto the acid/base systems aquakin knows (`carbonate`,
`acetate`, `propionate`, `butyrate`, `valerate`, `ammonia`, `phosphate`,
`sulfide`) and list the strong ions:

```yaml
speciation:
  field: pH
  temperature_field: T
  temperature_units: celsius        # or kelvin
  z_cation_eq: 3.28e-3              # net fixed cation charge (eq/L)
  totals:
    carbonate: {species: S_CO2, molar_mass: 12000}   # g C/m3 -> mol/L
    ammonia:   {species: S_NH,  molar_mass: 14000}   # g N/m3 -> mol/L
  strong_anions:
    - {species: S_SO4, molar_mass: 32000, charge: 2}
```

`molar_mass` converts the species' own units to mol/L (`mol/L = state /
molar_mass`), so the species' declared units fix it: the unit's own factor for
a molar species (1000 for mol/m³, 1 for kmol/m³), and a molecular weight in
g/mol times the unit's factor for a mass-based one (times 1000 for g/m³). A
species counted as an element (`g_N/m3`, `gP/m3`) takes that element's weight,
so ammonia in g N/m³ is 14000, not 17000. A value that does not fit the
species' declared units raises a `SpeciationUnitsWarning` when the model is
loaded, as does a block that leaves
`temperature_units` at its `celsius` default while its temperature condition
declares kelvin units. `n_iter` (default 40) must be at
least 20. `activity_model:` (`none`,
`davies` or `debye_huckel`) adds activity corrections. The shipped `adm1` and
`wats_sewer` models are complete examples.

**`precipitation:`** declares minerals that precipitate and dissolve at a rate
driven by their saturation index, computed from the free-ion activities at the
current pH. Each mineral gives its solubility product, its ions, and, to have
the precipitation reaction written for you, the precipitate species and a rate
constant:

```yaml
precipitation:
  pH_field: pH
  temperature_field: T
  temperature_units: kelvin
  activity_model: davies
  minerals:
    - name: calcite
      pKsp: 8.48
      order: 2
      solid: X_calcite
      rate_constant: {value: 10.0, units: 1/d, transform: positive_log}
      ions:
        - {species: S_Ca, molar_mass: 1000, count: 1, charge: 2}
        - {species: S_IC, molar_mass: 1000, count: 1, charge: 2, fraction: carbonate}
```

The reaction written for you is `<name>_precipitation`, with rate
`k * [solid] * {R_<name>}`: it is proportional to the solid already present, so
give the solid a small seed `default_concentration` or nothing precipitates.
A state built from zero (`concentrations(..., base="zero")`) drops that seed, and
an undersaturated tank dissolves it, so a metal dosed later needs a trace of the
solid in the reagent too.

A solve or steady state that ends up without a mineral warns with an
`AbsentMineralWarning` when a trace of it would grow, naming the mineral, where
and how fast. A plant is judged as a whole: a mineral supersaturated in one tank
that dissolves on its way round the recycle does not warn, and neither does one
whose reactants could form less than ten seeds of it. These are not checked:

- a solve inside `jit`, `grad` or `vmap`, which has no values to read, so also a
  calibration's own solves;
- `solve_sensitivity` and the `CFDReactor` step;
- what happens between the saved times (a dose that starts and ends between two
  of them), and all but 50 evenly spread states of a longer record;
- a solid whose `default_concentration` is 0, or that a biofilm holds fixed.

The check adds nothing to a solve whose model has no kinetic mineral, or that has
its minerals. The first solve of a plant that lacks one compiles the check
(about 6 s for the A²O plant); later ones take a fraction of a second.

One unit of the solid consumes `count * molar_mass / solid_molar_mass` units of
each ion, where `solid_molar_mass` converts the solid's units to mol/L as
`molar_mass` does an ion's. Left out, it is the factor of the solid's own unit
when that is an amount (1000 for mol/m³, 1 for kmol/m³), so ions in kmol/m³ and
a solid in mol/m³ are consumed at `count / 1000`; for a solid whose unit is not
an amount it is the ions' shared `molar_mass`. When the solid is a mass, give
it: calcite in g/m³ with calcium and carbon in g/m³ is

```yaml
    - name: calcite
      pKsp: 8.48
      order: 2
      solid: X_calcite             # g CaCO3/m3
      solid_molar_mass: 100090     # 100.09 g/mol * 1000
      rate_constant: {value: 10.0, units: 1/d}
      ions:
        - {species: S_Ca, molar_mass: 40078, count: 1, charge: 2}   # g Ca/m3
        - {species: S_IC, molar_mass: 12011, count: 1, charge: 2, fraction: carbonate}  # g C/m3
```

A mineral whose ions' `molar_mass` values differ and that gives no
`solid_molar_mass` is refused when the model loads, and a solid in mass units
without one raises a `SpeciationUnitsWarning`.
Each mineral also provides its saturation index `{SI_<name>}` and rate factor
`{R_<name>}` as condition fields, for a reaction you write yourself. A rate
that needs an ion's free activity itself (phosphate adsorbing onto a metal
hydroxide reads H2PO4⁻, say) declares it under `activities:`, and reads it as
`{<name>}`, in mol/L:

```yaml
precipitation:
  # ... as above ...
  activities:
    - {name: a_H2PO4, species: S_PO4, molar_mass: 1000, charge: 1, fraction: dihydrogen_phosphate}
```

An activity is computed exactly as a mineral's ion is, and adds nothing to the
ionic strength, so declaring one changes no saturation index. Besides the
acid/base fractions below, `bicarbonate` (HCO3⁻), `dihydrogen_phosphate`
(H2PO4⁻) and `hydrogen_phosphate` (HPO4²⁻) select the intermediate ions, for
an activity or a mineral ion alike.

Calcium pairs in solution with carbonate, phosphate and hydroxide (CaCO3⁰,
CaOH⁺, ...), and magnesium with phosphate and hydroxide (MgHPO4⁰, ...; its
carbonate pairs are not included), which leaves fewer free ions to precipitate. A block opts in to pairing with `ion_pairs:`, naming the species
that holds each paired total and the pairs to form:

```yaml
precipitation:
  # ... as above ...
  ion_pairs:
    components:
      Ca: {species: S_Ca, molar_mass: 1000}
      Mg: {species: S_Mg, molar_mass: 1000}
      carbonate: {species: S_IC, molar_mass: 1000}
      phosphate: {species: S_PO4, molar_mass: 1000}
    pairs: [CaCO3, CaHCO3, CaOH, CaHPO4, CaH2PO4, CaPO4, MgPO4, MgHPO4, MgH2PO4, MgOH]
```

The formation constants of the calcium pairs, with their enthalpies, are the
NIST values Hauduc et al. (2015, Table D.2) tabulate; those of the magnesium
pairs are Ohlinger et al.'s (1998, Table 1), at 25 °C without a temperature
correction. Every mineral ion and activity of a paired species then reads its
unpaired share, and the ionic strength the block builds counts the charged
pairs. Pairing is not yet available with `mode: equilibrium` minerals or
beside a `speciation:` block, whose charge-balance pH is solved without the
pairs; the model is refused at load.

`fraction:` takes the free ion from an acid/base total at the current pH; an
ion without it is taken as fully free. With an `activity_model`, that
speciation is activity-corrected the same way the pH solver's is, so a
saturation index is the true `log10(IAP/Ksp)` in activities. When the pH comes
from a `speciation:` block, give both blocks the same `activity_model`: the
pH is the hydrogen-ion activity with one and its concentration without, and a
`SpeciationUnitsWarning` says when the two differ. `mode: equilibrium` solves the
precipitate to its solubility limit algebraically instead
(`model.precipitation_equilibrium(C)`; with a `speciation:` block, at the pH the
water has once the mineral has formed), and
`supersaturation_form: bounded` keeps a very insoluble mineral's kinetics
well-conditioned while its ions stay well above their solve tolerance. Its rate
Jacobian is about `k·X/(2ν·S)` for an ion at concentration `S`, so where the
equilibrium drives an ion far below its tolerance, as a metal dosed in excess of
the phosphate does at neutral pH, the solve becomes stiff and can stop with a
`StepCollapseError`; solve such a dose with `mode: equilibrium` (the
`precipitation_metal_phosphate_equilibrium` model). The shipped
`precipitation_struvite_calcite`, `precipitation_metal_phosphate` (with its
`_bounded` and `_equilibrium` variants) and `asm2d_chemp` models show each form.

## Dissolved gases: `gases:`

A model can say which of its species are dissolved gases, and leave the gas
phase to the unit it runs in: the same model then runs in every unit, and the
units that own a gas phase transfer these species (a digester to its
headspace, an aerated tank to the air). This is the alternative to writing the
gas phase into the model as states, as `adm1` does with its headspace
(`S_gas_h2`, `S_gas_ch4`, `S_gas_co2`); no shipped model declares `gases:`
yet.

```yaml
gases:
  temperature_field: T            # the temperature condition
  temperature_units: kelvin       # or celsius
  pH_field: pH                    # needed only for a volatile_fraction
  species:
    SO2:  {gas: O2,  molar_mass: 32000}    # g O2/m3  -> mol/L
    SCH4: {gas: CH4, molar_mass: 64000}    # g COD/m3 -> mol/L (64 g COD/mol)
    SIC:  {gas: CO2, molar_mass: 12000, volatile_fraction: carbonate}
```

Each entry names a gas of the built-in library (`O2`, `N2`, `CO2`, `CH4`, `H2`)
and, as in `speciation:`, the `molar_mass` that converts the species' units to
mol/L. With `volatile_fraction: carbonate` only the un-ionised CO2 (H2CO3*) of
an inorganic-carbon total transfers, at the current pH.

The library holds each gas's Henry's-law solubility at 25 C and its
temperature dependence (the evaluated reviews in Sander, *Atmos. Chem. Phys.*
23, 10901, 2023) and its diffusivity in water (CRC Handbook), from which its
transfer coefficient relative to oxygen's follows, `(D / D_O2) ** 0.5`. An entry
can override any of them: `henry` (mol m-3 Pa-1 at 25 C), `henry_temperature`
(`d ln H / d(1/T)`, K) and `kL_ratio`. The compiled declaration is
`model.gases`.

An aerated tank strips the declared gases with `Aeration(stripped="model")`
(see [Other activated-sludge models](plants.md#other-activated-sludge-models)),
and `aquakin.plant.HeadspaceDigesterUnit` transfers them to its headspace.
