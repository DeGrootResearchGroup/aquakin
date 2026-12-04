Each species in a model file can declare its `phase:` (`soluble`,
`particulate` or `gas`), and the compiled model lists them as
`model.species_phases`. The clarifiers' settling species, a biofilm's
diffusing species, the digester gas states a measure leaves out, and the
editor's suggested solids now follow the declared phase instead of the species
name, so a particulate need not be named `X...`. A species without `phase:` is
classed by its name as before, and every shipped model declares the phase of
every species, so no shipped result changes.
