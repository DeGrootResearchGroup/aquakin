# Models

A **model** is the set of species, parameters and reactions that `aquakin`
integrates. Every reactor and plant runs one, so choose or write the model
first.

| If you want to… | Read |
|---|---|
| use a published model as it is: ozonation, UV/H₂O₂, ASM1–ASM3, ADM1, WATS, precipitation | [Model catalogue](model_catalog.md) |
| see how a shipped model compares with published data, misses included | [Model validation](model_validation.md) |
| see the UV/H₂O₂, ozone-bromate and sewer models against their data | [Validation: oxidation chemistry and sewers](validation_oxidation_sewers.md) |
| see the ASM1, ASM2d and ASM3 models against their data | [Validation: activated sludge](validation_activated_sludge.md) |
| see the two-step nitrification, anammox, comammox and N₂O models against their data | [Validation: nitrogen](validation_nitrogen.md) |
| see ADM1 and the precipitation models against their data | [Validation: digestion and precipitation](validation_digestion_precipitation.md) |
| write a model of your own, step by step | [Your first model](adding_models.md) |
| look up a key, a function or a rule of the model file | [YAML model format](model_format.md) |
| compute the pH from the state, precipitate minerals or declare dissolved gases | [pH, precipitation and dissolved gases](model_chemistry.md) |

A shipped model can also be the starting point for your own: a model file that
`extends:` one changes only what differs
([Inheriting a model](model_format.md#inheriting-a-model-extends)).

```{toctree}
:maxdepth: 2

model_catalog
model_validation
validation_oxidation_sewers
validation_activated_sludge
validation_nitrogen
validation_digestion_precipitation
adding_models
model_format
model_chemistry
```
