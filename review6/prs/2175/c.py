import warnings; warnings.simplefilter("ignore")
import numpy as np,jax,jax.numpy as jnp,aquakin,dataclasses
from aquakin.plant import *
from aquakin.plant import Plant
from aquakin.plant.storage import StorageTank
from aquakin.plant.mbr import MBRUnit
m=aquakin.load_model("asm1"); T={"T":293.15}; SI=m.species_index["SI"]
F={"SI":100.,"XI":50.}
def tk(p,n,src): p.add_unit(CSTRUnit(n,m,1000.,["in"],conditions=T)); p.connect(src,n+".in")
def run(tag,unit,inlet,port,par,Q=50.,frac=None):
  try:
    p=Plant("p",time_unit="d"); p.add_unit(unit); tk(p,"t",f"u.{port}"); p.add_influent("feed",m.influent(F,Q=Q),to=f"u.{inlet}")
    y0=p.initial_state(); s=p.state_slice("t") if hasattr(p,"state_slice") else None
    def f(v):
      o=p.solve((0.,1.),y0=y0,t_eval=jnp.array([1.]),params=p.default_parameters().at[p.parameter_index(par)].set(v)); return o.C_named("t","SI")[-1]
    g=[float(jax.grad(f)(v)) for v in (0.,1e-7)]; fd=float((f(1e-3)-f(0.))/1e-3)
    print(f"{tag:46s} by {par}: at 0 {g[0]:.6g}  at 1e-7 {g[1]:.6g}  difference {fd:.6g}",flush=True)
  except Exception as e: print(tag,type(e).__name__,str(e)[:300],flush=True)
tak=lambda **k:TakacsClarifier("u",m,area=100.,height=4.,**k)
run("ideal clarifier, underflow closed",IdealClarifier("u",m,underflow_Q=0.),"inlet","underflow","u.underflow_Q")
run("ideal clarifier, overflow closed",IdealClarifier("u",m,overflow_Q=0.),"inlet","overflow","u.overflow_Q")
run("takacs, underflow closed",tak(underflow_Q=0.),"inlet","underflow","u.underflow_Q")
run("setpoint splitter, pump off",SetpointSplitter("u",m,{"a":0.},"b"),"in","a","u.a")
run("storage, pump off",StorageTank("u",m,volume=100.,output_flow=0.),"in","out","u.output_flow")
run("storage, level control bias 0",StorageTank("u",m,volume=1000.,level_setpoint=500.,level_gain=0.,output_flow_bias=0.),"in","out","u.output_flow_bias")
run("mbr, no waste",MBRUnit("u",m,100.,waste_flow=0.,conditions=T),"feed","waste","u.waste_flow")
run("storage pump off, low, no feed",StorageTank("u",m,volume=100.,output_flow=0.,initial_fraction=.05),"in","out","u.output_flow",Q=0.)
run("storage pump off, half, no feed",StorageTank("u",m,volume=100.,output_flow=0.,initial_fraction=.5),"in","out","u.output_flow",Q=0.)
