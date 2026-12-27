import warnings, numpy as np, jax, jax.numpy as jnp, aquakin, tempfile, os
from aquakin.plant.bsm import *
from aquakin.plant.influent import load_bsm1_influent
import aquakin.plant.bsm.bsm2 as b2, aquakin.plant as ap
def W(name,f):
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try: r=f()
    except Exception as e: r=None; print("  EXC",type(e).__name__,str(e)[:200])
  print("##",name,len(w))
  for x in w: print("   ",x.category.__name__,os.path.basename(x.filename),x.lineno,str(x.message)[:330],flush=True)
  return r
m=aquakin.load_model("asm1")
def bsm1(Q=18446.,**k):
  p=build_bsm1(model=m); p.add_influent("f",m.influent({"SI":30.,"SS":69.5,"XS":202.32,"XB_H":28.,"SNH":31.56,"SALK":7.},Q=Q),to=p.influent_endpoint); return p
for w in ("dry","rain","storm"):
  p=build_bsm1(model=m); p.add_influent("f",load_bsm1_influent(w,m),to=p.influent_endpoint); W(w,p.check); print(p.check().warnings)
# plausibility
for n,v in {"asm3":{"SALK":5.},"asm2d":{"SALK":7.,"SNH4":30.},"adm1":{"S_IC":150.,"S_IN":100.}}.items():
  mm=aquakin.load_model(n)
  W(n,lambda:mm.concentrations(v))
  W(n+" inf",lambda:mm.influent(v,Q=1.))

a=aquakin.load_model("adm1")
from aquakin.plant import ADM1DigesterUnit, CSTRUnit, Plant
print(a.default_conditions().fields)
import inspect; print(inspect.signature(b2.build_bsm2)); print(inspect.signature(ADM1DigesterUnit))
r=aquakin.BatchReactor(a,a.default_conditions().with_(T=298.15)) ; W("batch 25C",lambda:r.solve(a.default_concentrations(),t_span=(0.,.1),t_eval=jnp.array([.1])))
# modest use: repeated solve in calibration-like loops: python's default filter
import subprocess
# seed in a spec, one warning or more
f=a.influent({"S_IN":100.},Q=170.)
p=Plant("d"); p.add_unit(CSTRUnit("t",aquakin.load_model("asm3"),volume=1000.,input_port_names=["in"],conditions={"T":293.15}))
m3=p.units["t"].model
W("add feed",lambda:p.add_influent("f",m3.influent({"SALK":5.},Q=100.),to="t.in"))
W("initial",lambda:p.initial_state({"t":m3.concentrations({"SALK":5.})}))
W("grad",lambda:jax.grad(lambda x:m3.concentrations({"SALK":x})[0])(5.))
