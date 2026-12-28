import warnings, inspect, numpy as np, jax.numpy as jnp, aquakin
import aquakin.plant.bsm as B, aquakin.plant.bsm.bsm2 as b2
from aquakin.plant.bsm import *
from aquakin.plant import influent as I
asm=b2.bsm2_asm1_model(); adm=aquakin.load_model("adm1")
load=getattr(B,"load_bsm2_influent",None) or getattr(I,"load_bsm2_influent")
ws=getattr(B,"bsm2_warm_start",None)
def mk():
  p=b2.build_bsm2(asm,adm); p.add_influent("f",load("dry",asm),to=p.influent_endpoint); return p
p=mk(); P=b2.bsm2_parameters(asm,adm); D=p.default_parameters()
d=[(n,float(D[p.parameter_index(n)]),float(P[p.parameter_index(n)])) for n in p.parameter_names()] if callable(getattr(p,"parameter_names",None)) else [(n,float(D[p.parameter_index(n)]),float(P[p.parameter_index(n)])) for n in getattr(p,"parameter_names",[])]
d=[x for x in d if x[1]!=x[2]]; print(len(d),"differ",d)
q=build_bsm1(); q0=q.default_parameters(); qc=build_bsm1_closed_loop(); 
i=q.parameter_index("asm1.muA"); print("bsm1 muA",float(q0[i]),"closed loop",float(qc.default_parameters()[qc.parameter_index("asm1.muA")]))
for tag,par in (("bsm2_parameters",P),("none",None)):
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); y0=ws(p) if ws else None
    s=p.solve((0.,7.),y0=y0,t_eval=jnp.linspace(0,7,673),params=par); e=evaluate_bsm2(p,s,par)
  print(tag,"OCI %.1f EQI %.1f sludge %.1f storage %s CH4 %.1f"%(e.oci,e.eqi,e.sludge_production,getattr(e,"sludge_storage_change",None),e.methane_production),[x.category.__name__+str(x.message)[:90] for x in w if "param" in str(x.message).lower()],flush=True)
