import sys,warnings,pathlib,aquakin,numpy as np,jax.numpy as jnp; warnings.simplefilter("ignore")
from aquakin.plant import *; import aquakin.plant as ap
print(aquakin.__file__)
m=aquakin.load_model_from_file("tmp/own.yaml")
p=ap.Plant("p",time_unit="d"); 
p.add_unit(ap.CSTRUnit("anox",m,volume=300.,conditions={"T":293.15},**({"input_ports":["in"]} if 0 else {}))) if 0 else None
from aquakin.plant import build_bsm1
import inspect
try:
    b=build_bsm1(model=m) if "model" in inspect.signature(build_bsm1).parameters else None
except Exception as e: print(repr(e)[:300]); b=None
print(inspect.signature(build_bsm1))
