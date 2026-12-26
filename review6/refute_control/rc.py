"""Point ROOT at the checkout (default) or v0.6.0 with AQ_ROOT."""
import os, sys, warnings, tempfile
ROOT = os.environ.get("AQ_ROOT", "/home/user/aquakin"); sys.path.insert(0, ROOT)
import aquakin, jax, numpy as np, jax.numpy as jnp
from aquakin.plant import *
from aquakin import IntegratorConfig, Aeration
