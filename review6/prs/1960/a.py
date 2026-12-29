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
for T in (None,283.15,288.15,293.15,293.155,298.15): run(f"bsm1 asm1 T {T}",lambda:b1(T=T))
run("closed 288",lambda:b1(T=288.15,b=build_bsm1_closed_loop))
run("takacs 288",lambda:b1(T=288.15,use_takacs=True))
run("no influent",lambda:b1(feed=False),solve=False)
run("no influent, tanks 288",lambda:b1(feed=False,T=None,conditions={"T":288.15}),solve=False)
run("tanks 288, feed no T",lambda:b1(conditions={"T":288.15}))
run("tanks 288, feed 293.15",lambda:b1(T=293.15,conditions={"T":288.15}))
run("set bsm 288",lambda:b1(aquakin.load_model("asm1",parameter_set="bsm"),T=288.15))
run("own params at solve",lambda:b1(T=288.15),kw={"params":lambda p:A.default_parameters()})
def ser(T):
  n=len(A.species); t=np.array([0.,1.,2.]); C=np.tile(np.asarray(A.influent(F,Q=1.).C)[:1] if np.ndim(A.influent(F,Q=1.).C)==2 else np.asarray(A.influent(F,Q=1.).C),(3,1))
  p=build_bsm1(A,use_takacs=False); p.add_influent("feed",InfluentSeries(t=t,Q=np.full(3,18446.),C=C,model=A,T=T)); return p
run("series T varying",lambda:ser(np.array([283.,293.,288.])))
run("series no T",lambda:ser(None))
def two():
  p=b1(); s=A.influent(F,Q=100.,T=285.); 
  p.add_influent("rain",s,to="tank2") if 0 else None; return p
run("a2o",lambda:build_a2o(aquakin.load_model("asm2d")),solve=False)
run("bsm2",lambda:build_bsm2(),solve=False)
for n in ("asm3","asm2d","asm1_ammonia","asm3_2step"):
  try:m=aquakin.load_model(n)
  except Exception as e: print(n,type(e).__name__);continue
  run(f"bsm1 {n} 288",lambda:b1(m,T=288.15),solve=False)
# spec edits
sp=b1(T=288.15).to_spec(); print(list(sp)); 
def edit(f):
  q=copy.deepcopy(sp); f(q); return q
import json
def cs(tag,q):
  r=check_spec(q); print(f"{tag:34s}",r["ok"],r.get("error","")[:200],[w[:130] for w in r.get("warnings",[])],"unfed",r.get("unfed"),flush=True)
cs("spec 288",sp); print(json.dumps(sp.get("parameters"),default=str)[:300]); print(json.dumps(sp.get("models"),default=str)[:300]); print(json.dumps(sp.get("influents"),default=str)[:300])
cs("spec no influents",edit(lambda q:q.pop("influents")))
cs("spec first connection gone",edit(lambda q:q["connections"].pop(0)))
def ch(q):
  q["parameters"]["asm1.muA"]=0.6
cs("one constant edited",edit(ch) if isinstance(sp.get("parameters"),dict) else sp)
cs("parameters removed",edit(lambda q:q.pop("parameters",None)))
p=b1(T=288.15)
jax.jit(lambda x:(p.check().warnings and x)*1.)(1.); print("inside jit ok")
print("compiled",[w[:60] for w in p.compile().check().warnings] if hasattr(p,"compile") and hasattr(p.compile(),"check") else "no check on compiled")
