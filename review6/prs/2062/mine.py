"""N2O of the footprint. (1) an SBR saved every 60 / 15 / 1 min over day 1. RIGHT: the 1 min figure, converging. (2) a tank that strips SN2O by Aeration(species=...). RIGHT: my trapezoid of kLa V C."""
import warnings; warnings.simplefilter('ignore')
import aquakin,jax.numpy as jnp,numpy as np
from aquakin.plant import *
m=aquakin.load_model('asm3_2step_n2o'); iN=m.species_index['SN2O']; print(aquakin.__file__,m.units[iN] if hasattr(m,'units') else '')
