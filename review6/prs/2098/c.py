import numpy as np, jax.numpy as jnp, aquakin
asm=aquakin.load_model("asm1"); B=aquakin.BatchReactor(asm,asm.default_conditions()); C=asm.default_concentrations(); T=jnp.array([.5,1.])
aquakin.calibrate(B,C,jnp.array([[31.],[31.]]),T,["muA"],observed_species=["SI"],laplace=False); print("first done")
aquakin.calibrate(B,C,jnp.array([[31.],[31.]]),T,["muA"],observed_species=["SI"],laplace=False); print("second done")
