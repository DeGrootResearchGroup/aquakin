"""ASM1->ADM1 interface setting edited in place: does live / compiled follow? RIGHT: an interface built with the setting."""
import warnings; warnings.simplefilter("ignore")
import numpy as np, jax.numpy as jnp, aquakin
from aquakin.plant import ASM1toADM1, Plant, ADM1DigesterUnit
import inspect; A,D=aquakin.load_model("asm1"),aquakin.load_model("adm1"); print(str(inspect.signature(ASM1toADM1))[:600])
