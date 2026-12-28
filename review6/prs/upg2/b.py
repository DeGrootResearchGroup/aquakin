import warnings; warnings.simplefilter("ignore")
import numpy as np, jax.numpy as jnp, aquakin, os, dataclasses
from aquakin.plant import *
import aquakin.plant.bsm.bsm2 as b2
def r(tag,f):
  try: print(tag,f(),flush=True)
  except Exception as e: print(tag,type(e).__name__+": "+str(e)[:260].replace("\n"," "),flush=True)
# row 3, BSM2
def bsm():
  p=b2.build_bsm2(); m=p.units["tank1"].model; p.add_influent("f",b2.bsm2_constant_influent(m),to=p.influent_endpoint); s=p.steady_state(); n=p.named_state(s.state)
  conn=[c.translator for c in p.connections if c.translator is not None]
  o=[]
  for tr in conn:
    if hasattr(tr,"_contents"): o.append(str(tr._contents)[:200])
  d=next(k for k in n if "digest" in k); return (s.converged,"digester S_IN %.6f reject pH-side"%float(n[d]["S_IN"]),"tank5 SNH %.4f"%float(n["tank5"]["SNH"]),"tank5 XB_H %.2f"%float(n["tank5"]["XB_H"]))
r("BSM2 steady",bsm)
# row 7: another model after connecting
a=aquakin.load_model("asm1"); a3=aquakin.load_model("asm3")
def two(change):
  p=Plant("p",time_unit="d")
  for n in ("t1","t2"): p.add_unit(CSTRUnit(n,a,volume=1000.,input_port_names=["in"],conditions={"T":293.15}))
  p.connect("t1","t2"); p.add_influent("f",a.influent({"SI":30.,"SS":60.,"XS":200.,"SNH":30.,"SALK":7.},Q=500.),to="t1.in")
  change(p); s=p.solve((0.,2.),t_eval=jnp.array([2.])); m=p.units["t2"].model
  return "solved; t2: "+", ".join(f"{k} {float(v):.3g}" for k,v in list(p.named_state(s.state[-1])["t2"].items())[:6])
r("no change",lambda:two(lambda p:None))
r("t2 to asm3 (other species)",lambda:two(lambda p:setattr(p.units["t2"],"model",a3)))
r("both to asm3",lambda:two(lambda p:[setattr(p.units[n],"model",a3) for n in ("t1","t2")]))
import re
src=open(os.path.join(os.path.dirname(aquakin.__file__),"models","asm1.yaml")).read() if os.path.exists(os.path.join(os.path.dirname(aquakin.__file__),"models","asm1.yaml")) else None
print("asm1 file", bool(src))
def kg(m):
  u={k:(v.replace("g_","kg_") if v.startswith("g_") else v) for k,v in m.species_units.items()}
  return dataclasses.replace(m,species_units=u) if dataclasses.is_dataclass(m) else None
r("t2 in kg",lambda:two(lambda p:setattr(p.units["t2"],"model",kg(a))))
