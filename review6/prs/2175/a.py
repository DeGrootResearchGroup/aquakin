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
def st(of,frac,**k):
  u=StorageTank("u",m,volume=100.,output_flow=of,**k); y=jnp.asarray(u.initial_state()).at[-1].set(frac*100.); return u,y
for of,Q in ((0.,0.),(50.,50.),(0.,50.),(50.,0.)):
  for fr in (.0,.005,.5,.995,1.):
    u,y=st(of,fr); go(f"storage of{of:g} Q{Q:g} V{fr}",lambda:u,Q,dy=y)
for w,Q in ((0.,0.),(0.,50.),(50.,50.),(50.,0.)):
  go(f"MBR w{w:g} Q{Q:g}",lambda:MBRUnit("u",m,100.,waste_flow=w,conditions=T),Q)
  go(f"pump {w:g} Q{Q:g}",lambda:SetpointSplitter("u",m,{"a":w},"b"),Q)
  go(f"pumps {w:g},0 Q{Q:g}",lambda:SetpointSplitter("u",m,{"a":w,"c":0.},"b"),Q)
  go(f"threshold {w:g} Q{Q:g}",lambda:ThresholdSplitter("u",m,w,"a","b"),Q)
  go(f"ideal clar under {w:g} Q{Q:g}",lambda:IdealClarifier("u",m,underflow_Q=w),Q)
  go(f"takacs under {w:g} Q{Q:g}",lambda:TakacsClarifier("u",m,underflow_Q=w),Q)
  go(f"primary {w:g} Q{Q:g}",lambda:PrimaryClarifier("u",m,100.,["in"]),Q)
