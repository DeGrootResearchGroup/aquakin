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

`molar_mass` converts the species' own units to mol/L: a molecular weight (in
g/mol, times 1000 for g/m³) for a mass-based species, a power of ten for a
molar one. A value that does not fit the species' declared units raises a
`SpeciationUnitsWarning` when the model is loaded, as does a block that leaves
`temperature_units` at its `celsius` default while its temperature condition's
default is above 200 (which reads as kelvin). `n_iter` (default 40) must be at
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
Each mineral also provides its saturation index `{SI_<name>}` and rate factor
`{R_<name>}` as condition fields, for a reaction you write yourself.
`fraction:` takes the free ion from an acid/base total at the current pH; an
ion without it is taken as fully free. With an `activity_model`, that
speciation is activity-corrected the same way the pH solver's is, so a
saturation index is the true `log10(IAP/Ksp)` in activities. `mode: equilibrium` solves the
precipitate to its solubility limit algebraically instead, and
`supersaturation_form: bounded` keeps a very insoluble mineral's kinetics
well-conditioned. The shipped `precipitation_struvite_calcite`,
`precipitation_metal_phosphate` (with its `_bounded` and `_equilibrium`
variants) and `asm2d_chemp` models show each form.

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
