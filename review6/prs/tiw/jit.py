import warnings, os, numpy as np, jax, jax.numpy as jnp, aquakin
from aquakin.plant import *
import aquakin.plant.bsm.bsm2 as b2
from aquakin.plant.bsm import build_bsm1
from aquakin.plant.influent import InfluentSeries
def W(name,f):
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try: r=f()
    except Exception as e: r=None; print("  EXC",name,type(e).__name__,str(e)[:200])
  print("##",name,[(x.category.__name__,os.path.basename(x.filename),x.lineno) for x in w],flush=True); return r
a=aquakin.load_model("adm1"); m3=aquakin.load_model("asm3"); m=aquakin.load_model("asm1")
def dig(T,**k):
  p=Plant("d",time_unit="d"); p.add_unit(ADM1DigesterUnit("dig",a,volume=3400.,input_port_names=["in"],conditions={"T":T})); p.add_influent("f",a.influent(Q=170.),to="dig.in"); return p
t=jnp.array([.5,1.])

p=dig(298.15); P=p.default_parameters()
W("jit fresh",lambda:jax.jit(lambda x:p.solve((0.,.5),y0=p.initial_state()*x,params=P,t_eval=t[:1]).state[-1,0])(1.0))
p2=dig(298.15); W("solve twice",lambda:[p2.solve((0.,.5),t_eval=t[:1]) for _ in range(2)])
