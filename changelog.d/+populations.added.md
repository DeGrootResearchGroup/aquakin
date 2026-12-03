A model file can declare its microbial populations in a `populations:` block:
each population's biomass, internal stores, the species it grows on and the
oxidized nitrogen it may produce. The compiled model lists them as
`model.populations`, and every shipped model with biomass declares the block.
The block is descriptive only and changes no simulated numbers.
