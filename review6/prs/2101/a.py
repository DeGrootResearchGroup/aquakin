import warnings,sys,time; warnings.simplefilter("ignore")
import numpy as np,jax,jax.numpy as jnp,aquakin,diffrax
from aquakin.plant import *
from aquakin.plant import Plant
from aquakin.plant.storage import StorageTank
from aquakin.plant.mixer import SetpointSplitter
m=aquakin.load_model("asm1"); SI=m.species_index["SI"]
# inert SI: closed forms / tight references by piecewise exact integration
def mk(expr,unit,feed=1000.,tu="d",C=100.):
  p=Plant("p",time_unit=tu); p.add_unit(SetpointSplitter("pump",m,{"on":expr},remainder_port="out")); p.add_unit(unit); p.add_influent("f",InfluentSeries.constant(m,{"SI":C},Q=feed),to="pump"); p.connect("pump.on",unit.name); return p
def exact(kind,sw,T,par,Cf=100.):
  """sw: list of (time, flow from then on); kind delay: Q'=(Qin-Q)/tau, L'=(Qin C-L)/tau; cstr: C'=Q/V (Cf-C)"""
  sw=sorted(sw); q=0.; t=0.; Q=L=0.; C=0.
  for (a,b) in list(zip(sw,sw[1:]+[(T,None)])):
    t0,q=a; t1=min(b[0],T); 
    if t0>=T: break
    d=t1-t0
    if kind=="delay": e=np.exp(-d/par); Q=q+(Q-q)*e; L=q*Cf+(L-q*Cf)*e
    else: C=Cf+(C-Cf)*np.exp(-q*d/par)
  return np.array([Q,L]) if kind=="delay" else np.array([C])
def run(p,T,y0=None,**k):
  t=time.time(); s=p.solve((0.,T),t_eval=jnp.array([T]),y0=y0,**k); return np.asarray(s.state)[-1],time.time()-t
MODES={"o3":{},"o5":dict(integrator=aquakin.IntegratorConfig(order=5)),"fast":dict(forward_fast=True),"loose":dict(rtol=1e-4,atol=1e-3),"tight":dict(rtol=1e-9)}
def val(p,kind,y): 
  n=p.named_state(jnp.asarray(y))[kind]; 
  if kind=="delay": ks=list(n); return np.array([[float(v) for k,v in n.items() if k.lower() in("q","flow")][0],float([v for k,v in n.items() if k.endswith("SI")][0])])
  return np.array([float(n["SI"])])
def case(tag,expr,sw,T,tu="d",modes=MODES,units=("delay","cstr")):
  for kind in units:
    u=(lambda:HydraulicDelayUnit("delay",m,tau=.5)) if kind=="delay" else (lambda:CSTRUnit("cstr",m,50.,["in"],conditions={"T":293.15}))
    p=mk(expr,u(),tu=tu); y0=p.initial_state()*0.; ex=exact(kind,sw,T,.5 if kind=="delay" else 50.); o=[]
    for n,k in modes.items():
      try: y,_=run(p,T,y0,**k); v=val(p,kind,y); o.append(f"{n} {np.max(np.abs(v-ex)/(np.abs(ex)+1e-9*100)):.0e}")
      except Exception as e: o.append(f"{n} {type(e).__name__}")
    print(f"{tag:34s}{kind:6s}",o,flush=True); jax.clear_caches()
