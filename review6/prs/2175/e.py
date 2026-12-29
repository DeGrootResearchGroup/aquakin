import warnings; warnings.simplefilter("ignore")
import numpy as np,jax,jax.numpy as jnp,aquakin,inspect
from aquakin.plant import *
from aquakin.plant.streams import Stream
from aquakin.plant.mbr import MBRUnit
from aquakin.plant.storage import StorageTank
from aquakin.plant.sbr import SBRUnit
from aquakin.plant.mixer import *
m=aquakin.load_model("asm1"); C=1.5*m.default_concentrations()+1; T={"T":293.15}
def P(u): return jnp.concatenate([m.default_parameters(),jnp.asarray(getattr(u,"flow_param_defaults",list)(),dtype=float)])
def show(tag,u,Q,pi=(),dy=None,t=0.):
  """derivatives of [outlet flows, sum of rhs] by feed and by each own setting; the tie, right side, left side by finite differences"""
  y=jnp.asarray(u.initial_state()) if dy is None else dy; p0=P(u); port=u.input_ports[0]; n=m.n_params if hasattr(m,"n_params") else len(m.default_parameters())
  def f(x):
    p=p0.at[n:].add(x[1:]); s=Stream(Q=x[0],C=C,model=m); o=u.compute_outputs(jnp.asarray(t),y,{port:s},p)
    r=u.rhs(jnp.asarray(t),y,{port:s},p) if y.size else jnp.zeros(1)
    return jnp.concatenate([jnp.stack([o[k].Q for k in o]),jnp.reshape(r[0],(1,)),jnp.reshape(r[-1],(1,))])
  k=len(p0)-n; x0=jnp.zeros(k+1).at[0].set(Q); J=np.asarray(jax.jacfwd(f)(x0)); Jr=np.asarray(jax.jacrev(f)(x0)); h=1e-4
  names=["feed"]+list(getattr(u,"flow_param_names",list)() if callable(getattr(u,"flow_param_names",None)) else range(k)); outs=list(u.output_ports)+["rhs0","rhs-1"]
  for i in range(k+1):
    e=np.zeros(k+1); e[i]=h; R=np.asarray((f(x0+e)-f(x0))/h); L=np.asarray((f(x0)-f(x0-e))/h) 
    z=lambda a:np.array2string(np.asarray(a),precision=3,suppress_small=True,max_line_width=200)
    print(f"{tag:26s} by {str(names[i]):12s} {outs} AD {z(J[:,i])} right {z(R)} left {z(L)}",("" if np.allclose(J,Jr,equal_nan=True) else "FWD!=REV"),"" if np.allclose(J[:,i],R,atol=1e-3,rtol=1e-3) else ("=left" if np.allclose(J[:,i],L,atol=1e-3,rtol=1e-3) else "NEITHER"),flush=True)
def go(tag,mk,*a,**k):
  try: show(tag,mk(),*a,**k)
  except Exception as e: print(tag,"ERR",type(e).__name__,str(e)[:250])

from aquakin.plant.disinfection import ChlorineContactUnit,UVUnit
0 and print(inspect.signature(ChlorineContactUnit)); 0 and print(inspect.signature(HydraulicDelayUnit)); 0 and print(inspect.signature(SBRUnit))
def J(tag,u):
  y=jnp.asarray(u.initial_state())*(1+.1*jnp.arange(u.initial_state().size)/u.initial_state().size); p=P(u); port=u.input_ports[0]
  f=lambda q:u.rhs(jnp.asarray(0.01),y,{port:Stream(Q=q,C=C,model=u.model)},p)
  a,b=[np.asarray(jax.jacfwd(f)(q)) for q in (0.,1e-7)]; print(tag,"rhs by closed feed vs barely open: max diff",np.abs(a-b).max(),"of",np.abs(b).max(),flush=True)
def go2(t,mk):
  try: J(t,mk())
  except Exception as e: print(t,type(e).__name__,str(e)[:300])
go2("takacs",lambda:TakacsClarifier("u",m,area=100.,height=4.,underflow_Q=0.))
go2("takacs under 50",lambda:TakacsClarifier("u",m,area=100.,height=4.,underflow_Q=50.))
go2("chlorine",lambda:ChlorineContactUnit("u",m,volume=100.,dose=5.,ct_per_log=2.))
go2("sbr storage",lambda:SBRUnit("u",m,[SBRPhase("fill",.1,feed=True),SBRPhase("react",.5)],1000.,feed_flow=50.,decant_flow=5000.,settling=InterfaceSettling(1.,1.),conditions=T,feed="storage",storage_volume=100.))

import sys
from aquakin.plant.bsm import build_bsm2,build_bsm1_closed_loop
from aquakin.plant import Plant
F={"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.}
o={}
def s1():
  p=Plant("p",time_unit="d"); u=SBRUnit("u",m,[SBRPhase("fill",.1,feed=True),SBRPhase("react",.5)],1000.,feed_flow=50.,decant_flow=5000.,settling=InterfaceSettling(1.,1.),conditions=T,feed="storage",storage_volume=100.); p.add_unit(u); p.add_influent("feed",m.influent(F,Q=5.),to="u.feed"); return p
def s2():
  p=build_bsm2(); 
  if not p.influents: p.add_influent("feed",p.units["primary"].model.influent(F,Q=20000.,T=288.))
  return p
for n,mk,tt in (("sbr",s1,2.),("bsm2",s2,1.)):
  try: p=mk(); r=p.solve((0.,tt),y0=p.initial_state(),t_eval=np.linspace(0,tt,5)); o[n]=np.asarray(r.state); print(n,"solved",flush=True)
  except Exception as e: print(n,type(e).__name__,str(e)[:400],flush=True)
np.savez(sys.argv[1],**o)
