import warnings,sys,time,numpy as np,jax,jax.numpy as jnp,aquakin
from aquakin.plant import *
from aquakin.plant import Plant
adm=aquakin.load_model("adm1"); asm=aquakin.load_model("asm1"); NEW="WashedOutWarning" in dir(__import__("aquakin.plant",fromlist=["x"]))
def go(tag,p,y0=None,show=(),**k):
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); s=time.time()
    try: r=p.steady_state(y0=y0,**k)
    except Exception as e: print(f"{tag:44s} RAISES {type(e).__name__} {str(e)[:260]}",flush=True); return None
  n=p.named_state(r.state)
  print(f"{tag:44s} conv {r.converged} {r.method} {time.time()-s:.1f}s",{f"{u}.{x}":float(f"{n[u][x]:.3g}") for u,x in show},"WARN" if any("steady state without" in str(x.message) for x in w) else "silent",[str(x.message)[:(420 if 'steady state without' in str(x.message) else 80)] for x in w],flush=True); return r
def dig(names=("dig",),Q=100.,feed={},ac=(20.,)*3,tu="d"):
  p=Plant("acetate",time_unit=tu); f=1. if tu=="d" else 1/24 if tu=="h" else 1/86400
  for n,a in zip(names,ac):
    p.add_unit(ADM1DigesterUnit(name=n,model=adm,volume=2000.))
    p.add_influent("feed_"+n,InfluentSeries.constant(adm,Q=Q*f,**{**dict(S_ac=a,S_su=0.,S_IN=.02,S_IC=.02,S_cat=.1),**feed}),to=n)
  return p
def moved(p,seed,amp,keep=None):
  y=p.initial_state(); r=np.random.default_rng(seed); z=y*(1+amp*r.uniform(-1,1,y.shape)); return z
def cstr(tu,Q=100.,V=100.,start=None,feed={}):
  f={"d":1.,"h":1/24,"s":1/86400,"min":1/1440}[tu]
  p=Plant("c",time_unit=tu); p.add_unit(CSTRUnit("t",asm,V,["in"],conditions={"T":293.15},aeration=Aeration(kla=240.,do_sat=8.) if 0 else None))
  p.add_influent("feed",asm.influent({"SS":60.,"SNH":30.,"SALK":7.,"SO":8.,**feed},Q=Q*f),to="t.in"); return p
if __name__=="__main__":
  # 1 wrong roots of the acetate digester
  p=dig(); show=[("dig","X_ac"),("dig","S_ac")]
  for s in range(12): go(f"acetate dig moved 20% seed {s}",p,moved(p,s,.2),show)
  # clocks: true washout at another plant clock
  for tu in ("d","h","min","s"): go(f"true washout, clock {tu}",cstr(tu),None,[("t","XB_H"),("t","XB_A")])
  for tu in ("h","s"):
    q=dig(tu=tu)
    for s in range(3): go(f"acetate dig clock {tu} seed {s}",q,moved(q,s,.2),show)
