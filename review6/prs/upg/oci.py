import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp
from aquakin.plant.bsm import *
from aquakin.plant.influent import load_bsm1_influent
import aquakin.plant.bsm.bsm2 as b2
def run(tag,p,y0):
  s=p.solve((0.,7.),y0=y0,t_eval=jnp.linspace(0,7,673)); e=evaluate_bsm2(p,s)
  print(tag,"EQI %.1f OCI %.1f sludge %.1f storage %s CH4 %.1f"%(e.eqi,e.oci,e.sludge_production,getattr(e,"sludge_storage_change",None),e.methane_production),flush=True)
p=build_bsm2(); m=p.units["tank1"].model
q=build_bsm2(asm1_model=m); q.add_influent("f",b2.bsm2_constant_influent(m),to=q.influent_endpoint)
ss=q.steady_state().state
run("const from ss",q,ss); run("const from initial",q,None)
p.add_influent("f",load_bsm1_influent("dry",m),to=p.influent_endpoint)
run("dry from initial",p,None); run("dry from const ss",p,ss)
