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
sp=dict(t_eval=jnp.array([0.5]))
for q in (18446.,18446/24,18446*4,18446*24): 
  p=W(f"build {q}",lambda:bsm1(q)); W(f"solve {q}",lambda:p.solve((0.,.5),**sp)); 
p=bsm1(18446/24)
W("steady",p.steady_state); W("check",p.check)
print(p.check().ok, p.check().warnings)
W("twice",lambda:[p.solve((0.,.5),**sp) for _ in range(3)])
W("sens",lambda:p.solve_sensitivity(p.default_parameters(),["asm1.muH"],t_span=(0.,.5)))
W("ss to",lambda:p.run_to_steady_state(t_max=1.) )
# bsm2
def bsm2(T=None,**k):
  p=build_bsm2(**k); p.add_influent("f",b2.bsm2_constant_influent(p.units["tank1"].model,T=T),to=p.influent_endpoint); return p
p=W("bsm2 build",lambda:bsm2(bypass=b2.InfluentBypass(),hydraulic_delay=b2.HydraulicDelay(),reject=b2.RejectStorage())); W("bsm2",lambda:p.solve((0.,.2),t_eval=jnp.array([.2]))); print(p.check().warnings,p.design_flow)
d=tempfile.mkdtemp(); 
from aquakin.plant.spec import plant_from_spec
s=p.to_spec() if hasattr(p,"to_spec") else None; print("spec",s and s.get("design_flow"))
if s:
  q=W("read",lambda:plant_from_spec(s)); print(q.design_flow)
  for u in s["units"]:
    if "igest" in str(u): print(str(u)[:300]); break
for w in ("dry","rain","storm"):
  p=build_bsm1(model=m); p.add_influent("f",load_bsm1_influent(w,m),to=p.influent_endpoint); W(w,p.check); print(p.check().warnings)
# plausibility
for n,v in {"asm3":{"SHCO":5.},"asm2d":{"SALK":7.,"SNH4":30.},"adm1":{"S_IC":150.,"S_IN":100.}}.items():
  mm=aquakin.load_model(n)
  W(n,lambda:mm.concentrations(v))
  W(n+" inf",lambda:mm.influent(v,Q=1.))
