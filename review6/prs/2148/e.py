exec(open("2148/a.py").read().split("# fast reversible")[0])
from aquakin.plant import *
from aquakin.plant import Plant
from aquakin.plant.sensitivity import PlantSensitivitySettings as PS
F={"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.}
from aquakin.plant.bsm import build_bsm1
def tank(n,V=1000.,Q=500.,T=293.15,scale=None,act=None):
  m=aquakin.load_model(n); p=Plant("p",time_unit="d"); u=ADM1DigesterUnit("t",m,V,["in"]) if n=="adm1" else CSTRUnit("t",m,V,["in"],conditions={k:v for k,v in {"T":T,"pH":7.2}.items() if k in m.conditions_required} if hasattr(m,"conditions_required") else {"T":T})
  p.add_unit(u); C=np.asarray(m.default_concentrations()); C2=C*np.random.default_rng(3).uniform(.1,3,len(C)); C3=C*np.random.default_rng(4).choice([0.,0.02,2.],len(C))
  p.add_influent("feed",InfluentSeries(t=jnp.array([0.,5.,5.2,9.,9.1,40.]),Q=jnp.full(6,Q),C=jnp.stack([C2,C2,C3,C3,C2,C2]),model=m),to="t.in"); return p
def b1():
  m=aquakin.load_model("asm1"); p=build_bsm1(m,use_takacs=False); p.add_influent("feed",m.influent(F,Q=18446.)); return p
L=[("bsm1",b1,3.)]+[(n,(lambda n=n:tank(n)),20.) for n in ("asm3_2step_n2o","asmn_n2o","adm1","precipitation_metal_phosphate","precipitation_struvite_calcite","asm2d_chemp")]
for n,mk,T in L:
  try: p=mk(); pp=p.default_parameters(); nm=p.parameter_names(); w=[int(i) for i in np.random.default_rng(1).choice(len(nm),3,replace=False)]; y0=p.initial_state()
  except Exception as e: print(n,"BUILD",type(e).__name__,str(e)[:200],flush=True); continue
  res={}
  for tol in ({},dict(rtol=1e-4),dict(rtol=1e-7)):
    k="def" if not tol else str(tol["rtol"])
    for c in ("staggered","fast"):
      t0=time.time()
      try:
        if c=="fast": s=p.solve((0.,T),t_eval=np.linspace(0,T,9),y0=y0,forward_fast=True,**tol); res[c,k]=(np.asarray(s.state),None); st=""
        else: q=p.solve_sensitivity(pp,w,t_span=(0.,T),t_eval=np.linspace(0,T,9),y0=y0,settings=PS(**tol),return_stats=True); res[c,k]=(np.asarray(q[1]),np.asarray(q[2])); st={a:(int(b) if np.ndim(b)==0 else "") for a,b in (q[3].items() if isinstance(q[3],dict) else vars(q[3]).items() if hasattr(q[3],"__dict__") else [])}
        print(n,c,k,st,f"{time.time()-t0:.0f}s",flush=True)
      except Exception as e: print(n,c,k,type(e).__name__,str(e)[:160],flush=True)
  for c in ("staggered","fast"):
    ref=res.get((c,"1e-07"))
    for k in ("def","0.0001"):
      a=res.get((c,k))
      if a is None or ref is None: continue
      f=lambda x,y:np.max(np.abs(x-y)/(np.max(np.abs(y),0)+1e-4*np.max(np.abs(y))))
      print("   ",n,c,k,"state err %.0e"%f(a[0],ref[0]),"" if a[1] is None else "sens err %.0e"%f(a[1],ref[1]),flush=True)
