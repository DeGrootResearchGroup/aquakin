import warnings; warnings.simplefilter("ignore")
import aquakin,jax,jax.numpy as jnp,numpy as np,time
from aquakin.plant import *; from aquakin.plant.bsm import *
a1=bsm2_asm1_model(); ad=aquakin.load_model("adm1")
for T in (308.15,328.15):
  p=build_bsm2(a1,ad,do_control=False); p.add_influent("feed",bsm2_constant_influent(a1)); p.units["digester"].conditions["T"]=T; q=bsm2_parameters(a1,ad); r=p.steady_state(params=q,y0=bsm2_warm_start(p)); n=p.named_state(r.state); print(T,r.converged,"tank5 SALK",float(n["tank5"]["SALK"]),"SNH",float(n["tank5"]["SNH"]),"S_IC dig",float(n["digester"]["S_IC"]),"sum",repr(float(jnp.sum(r.state))),flush=True)
