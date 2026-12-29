import warnings,copy,traceback,numpy as np,jax,aquakin
from aquakin.plant import *
from aquakin.plant import Plant
from aquakin.plant.a2o import build_a2o
from aquakin.plant.bsm import *
from aquakin.plant.bsm import build_bsm1,build_bsm1_closed_loop,build_bsm2,bsm2_asm1_model
from aquakin.plant.spec import check_spec
F={"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.}
A=aquakin.load_model("asm1")
def run(tag,mk,solve=True,kw={}):
  try: p=mk()
  except Exception as e: return print(f"{tag:34s} BUILD {type(e).__name__} {str(e)[:150]}")
  try: c=p.check(); cw=c.warnings; s=f"ok {c.ok}"
  except Exception as e: cw=[]; s=f"CHECK RAISES {type(e).__name__} {str(e)[:150]}"
  sw=[]
  if solve:
    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      try: p.solve(t_span=(0.,1e-3),t_eval=np.array([1e-3]),**{k:v(p) for k,v in kw.items()})
      except Exception as e: s+=f" SOLVE RAISES {type(e).__name__} {str(e)[:100]}"
    sw=[str(x.message) for x in w]
  t=lambda L:[m for m in L if "hold at" in m and "reads them" in m]
  same=t(cw)==t(sw)
  print(f"{tag:34s} {s} check {len(t(cw))} solve {len(t(sw))} {'SAME' if same else 'DIFFER'} | {(t(cw) or [''])[0][:150]} | other: check {[m[:60] for m in cw if m not in t(cw)]} solve {[m[:60] for m in sw if m not in t(sw)]}",flush=True)
  return p
def b1(m=A,T=None,b=build_bsm1,feed=True,**k):
  p=b(m,use_takacs=k.pop("use_takacs",False),**k)
  if feed: p.add_influent("feed",m.influent({x:v for x,v in F.items() if x in m.species_index},Q=18446.,T=T))
  return p

import json
sp=b1(T=288.15).to_spec()
def edit(f):
  q=copy.deepcopy(sp); f(q); return q
def cs(tag,q):
  r=check_spec(q); print(f"{tag:34s}",r["ok"],r.get("error","")[:200],[w[:130] for w in r.get("warnings",[])],"unfed",r.get("unfed"),flush=True)

U=sp["units"]
cs("influent T removed",edit(lambda q:q["units"]["feed"].pop("T")))
cs("influent T null",edit(lambda q:q["units"]["feed"].__setitem__("T",None)))
cs("influent T in Celsius",edit(lambda q:q["units"]["feed"].__setitem__("T",15.)))
def no(q): q["units"].pop("feed"); q["connections"]=[c for c in q["connections"] if "feed" not in str(c)]; q.pop("influent_endpoint",None)
cs("no influent",edit(no))
def nc(q): q["connections"]=[c for c in q["connections"] if "feed" not in str(c)]
cs("influent not connected",edit(nc))
def tk(q):
  q["units"]["feed"].pop("T"); q["units"]["tank3"]["conditions"]["T"]=288.15
cs("one tank set to 15",edit(tk)); print(sp["connections"][:3])
