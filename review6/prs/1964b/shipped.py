"""False alarms and stale numbers on shipped plants: compile with every warning recorded; edit in place; compile again; compare the right-hand side with a freshly built edited plant."""
import warnings, sys, pathlib, tempfile, numpy as np, jax.numpy as jnp, aquakin, time
from aquakin.plant import *
from aquakin.plant.bsm import *
import aquakin.plant.bsm.bsm1 as b1
from aquakin.plant import build_a2o,a2o_influent
from aquakin.study.templates import new_project
print(aquakin.__file__); a1=aquakin.load_model("asm1"); ad=aquakin.load_model("adm1"); a2=aquakin.load_model("asm2d")
def rec(f):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: r=f()
        except Exception as e: r=f"{type(e).__name__}: {str(e)[:200]}"
    return r,[str(w.message)[:200] for w in W]
def val(p):
    y=p.initial_state()*1.03+.01; return np.concatenate([np.asarray(y),np.asarray(p.derivative(y,t=.1)),np.asarray(p.default_parameters())])
def rel(a,b): return a if isinstance(a,str) else b if isinstance(b,str) else "shape" if a.shape!=b.shape else float(np.max(np.abs(a-b)/(np.abs(a)+1e-9*np.abs(a).max())))
def tpl(n):
    d=tempfile.mkdtemp()+"/x"; new_project(d,n); return Plant.from_spec(d+"/flowsheet.yaml")
def f1(): p=build_bsm1(a1); p.add_influent("feed",a1.influent(Q=18446.,SS=60.,XS=200.,SNH=30.,SALK=7.)); return p
def f1c(): p=b1.build_bsm1_closed_loop(sensors="benchmark"); p.add_influent("feed",p.units["tank1"].model.influent(Q=18446.,SS=60.,XS=200.,SNH=30.,SALK=7.)); return p
def f2(**k): p=build_bsm2(a1,ad,**k); p.add_influent("feed",bsm2_constant_influent(a1)); return p
def fa(m=a2): p=build_a2o(m); p.add_influent("feed",a2o_influent(m)); return p
def zoned(clock="d"):
    k={"d":1.,"h":24.}[clock]; p=Plant("z",time_unit=clock); X=dict(conditions={"T":288.15}); t=ActivatedSludgeTank("works",a1,zones=[TankZone("an",1000.),TankZone("ae",2000.,aerated=True)],input_port_names=["feed","ras"],aeration=Aeration(kla=120./k),internal_recycle=("ae","an",20000./k),**X) if False else None
    return p
E={"tank volume":lambda p:setattr(p.units[[n for n in p.units if hasattr(p.units[n],"aeration") and hasattr(p.units[n],"volume")][-1]],"volume",1777.),
   "aeration":lambda p:setattr(p.units[[n for n in p.units if getattr(p.units[n],"aeration",None) is not None and hasattr(p.units[n],"volume")][0]],"aeration",Aeration(kla=77.,species=[n for n in ("SO","SO2") if n in p.units[[u for u in p.units if getattr(p.units[u],"aeration",None) is not None and hasattr(p.units[u],"volume")][0]].model.species_index][0])),
   "temperature":lambda p:p.set_temperature(12. if False else 285.15),
   "conditions in place":lambda p:[u.conditions.update(T=284.15) for u in p.units.values() if isinstance(getattr(u,"conditions",None),dict) and "T" in u.conditions]}
K={"template bsm1":lambda:tpl("bsm1"),"template bsm2":lambda:tpl("bsm2"),"bsm1":f1,"bsm1 closed loop":f1c,"bsm2 heat+reject":lambda:f2(temperature_model=HeatBalanceTemperature(),reject=RejectStorage(control=True)),"a2o":fa,"bsm1 respec":lambda:Plant.from_spec(f1().to_spec()),"a2o respec":lambda:Plant.from_spec(fa().to_spec())}
for k,f in K.items():
    t0=time.time(); p,_=rec(f); 
    if isinstance(p,str): print(k,p); continue
    c,w=rec(p.compile); v0=val(p); a=rel(v0,val(c)) if not isinstance(c,str) else c; print(f"== {k}: warnings at compile {w}; compiled vs live {a}",flush=True)
    for e,ed in E.items():
        p,_=rec(f); q,_=rec(f); x,_=rec(p.compile); vx=val(x); val(p); ex,_=rec(lambda:ed(p)); ey,_=rec(lambda:ed(q)); n,wn=rec(p.compile); R,_=rec(lambda:val(q)); 
        print(f"   {e}: {ex if isinstance(ex,str) else ''} live vs fresh {rel(R,rec(lambda:val(p))[0])} recompiled vs fresh {rel(R,val(n)) if not isinstance(n,str) else n} old compiled moved {rel(vx,val(x))} moved {rel(v0,R)!=0} {'WARN '+str(wn) if wn else ''}",flush=True)
    print("  ",round(time.time()-t0),"s")
