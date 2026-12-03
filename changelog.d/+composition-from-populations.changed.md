The shipped composition table for the ASM and ADM1 families now takes each
model's biomass and storage species from its `populations:` block rather than
from a fixed list of species names. Every shipped model gives the same table as
before; a model that extends one and changes its populations now gets
composition content that matches.
