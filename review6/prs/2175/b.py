import sys,warnings; warnings.simplefilter("ignore")
import numpy as np,jax,jax.numpy as jnp,aquakin,time,pathlib
from aquakin.plant import *
from aquakin.plant import Plant
from aquakin.plant.storage import StorageTank
from aquakin.plant.mbr import MBRUnit
from aquakin.plant.bsm import *
from aquakin.plant.bsm import build_bsm1,build_bsm2
import aquakin.plant.bsm as B
m=aquakin.load_model("asm1"); T={"T":293.15}
F={"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.}
out={}
# 1 clarifiers: closed feed -> tank after it
def clar(kind):
  p=Plant("p",time_unit="d")
  p.add_unit(IdealClarifier("c",m,underflow_Q=0.) if kind=="ideal" else TakacsClarifier("c",m,area=100.,height=4.,underflow_Q=0.) if kind=="takacs" else PrimaryClarifier("c",m,100.,["in"]))
  p.add_influent("feed",m.influent(F,Q=1.),to=f"c.{p.units["c"].input_ports[0]}" if kind!="x" else None); return p
import dataclasses
def grad_feed(p,Q,name="feed"):
  f=p.influents[name]; y0=p.initial_state()
  def g(q):
    p.influents[name]=dataclasses.replace(f,Q=jnp.ones_like(f.Q)*q); 
    o=p.solve((0.,1.),y0=y0,t_eval=jnp.array([1.])); 
    return jnp.concatenate([o.state[-1]])
  J=np.asarray(jax.jacrev(g)(Q)); p.influents[name]=f; return J
for k in ("ideal","takacs","primary"):
  try:
    u=clar(k); 
    c=u.units["c"]
    f=lambda q: jnp.stack([s.Q for s in c.compute_outputs(jnp.asarray(0.),jnp.asarray(c.initial_state()),{c.input_ports[0]:aquakin.plant.streams.Stream(Q=q,C=m.default_concentrations()+1,model=m)},jnp.concatenate([m.default_parameters(),jnp.asarray(c.flow_param_defaults(),float)])).values()])
    print(k,c.output_ports,"flows by closed feed",jax.jacfwd(f)(0.),"barely",jax.jacfwd(f)(1e-6))
    if c.initial_state().size:
      a,b=grad_feed(u,0.),grad_feed(u,1e-7); print(k,"plant: max rel diff of grad at 0 and 1e-7",np.max(np.abs(a-b))/np.max(np.abs(b)))
  except Exception as e: print(k,type(e).__name__,str(e)[:200])
# 2 numbers
def mk1(T=None,**k):
  p=build_bsm1(m,use_takacs=k.get("tk",False)); p.add_influent("feed",m.influent(F,Q=18446.)); return p
def sbr():
  from aquakin.plant.sbr import SBRUnit
  return None
def stor():
  p=Plant("p",time_unit="d"); p.add_unit(StorageTank("s",m,volume=100.,output_flow=30.)); p.add_unit(MBRUnit("mbr",m,100.,waste_flow=5.,conditions=T)); p.connect("s.out","mbr.feed")
  p.add_influent("feed",m.influent(F,Q=50.),to="s.in"); return p
for tag,mk,tt in (("bsm1",mk1,5.),("bsm1 takacs",lambda:mk1(tk=True),2.),("storage+mbr",stor,10.)):
  p=mk(); y0=p.initial_state(); s=time.time(); r=p.solve((0.,tt),y0=y0,t_eval=np.linspace(0,tt,6)); out[tag]=np.asarray(r.state); a=time.time()-s; s=time.time(); p.solve((0.,tt),y0=y0*1.0,t_eval=np.linspace(0,tt,6)).state.block_until_ready(); print(tag,"first",round(a,1),"second",round(time.time()-s,2),"steps",getattr(r,"stats",{}).get("num_steps") if isinstance(getattr(r,"stats",{}),dict) else "")
np.savez(sys.argv[1],**{k.replace(" ","_").replace("+","_"):v for k,v in out.items()})
