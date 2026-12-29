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
print(json.dumps(sp["units"],default=str)[:500]); P=sp["models"]["asm1"]["parameters"]
cs("spec",sp)
inf=[k for k,v in sp["units"].items() if "influent" in str(v.get("type","")).lower()]; print(inf,sp["files"])
cs("influent T removed",edit(lambda q:[q["units"][k].pop("T",None) for k in inf]))
cs("no influent",edit(lambda q:([q["units"].pop(k) for k in inf],q.__setitem__("connections",[c for c in q["connections"] if not any(k in str(c) for k in inf)]))))
cs("first connection gone",edit(lambda q:q["connections"].pop(0)))
cs("muA edited",edit(lambda q:q["models"]["asm1"]["parameters"].__setitem__("muA",.6)))
def al(q): q["models"]["asm1"]["parameters"].update(muH=6.,muA=.8,bH=.62,ka=.08)
cs("all four at 20 degC",edit(al))
cs("model parameters removed",edit(lambda q:q["models"]["asm1"].pop("parameters")))
cs("KS dropped",edit(lambda q:q["models"]["asm1"]["parameters"].pop("KS")))
p=b1(T=288.15)
jax.jit(lambda x:len(p.check().warnings)*x)(1.); print("inside jit ok")
import tempfile,os; d=tempfile.mkdtemp(); p.to_spec(d+"/flowsheet.yaml")
open(d+"/study.yaml","w").write("""name: s
plant: flowsheet.yaml
simulate: {days: 0.01}
""")
os.system(f"cd {d}; cat study.yaml; python -W ignore::UserWarning -m aquakin.cli --help 2>&1 | head -30; aquakin check flowsheet.yaml 2>&1 | cut -c1-400 | head; aquakin check study.yaml 2>&1 | cut -c1-400|head")
