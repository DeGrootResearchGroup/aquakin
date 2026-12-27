import warnings; warnings.simplefilter("ignore")
import dataclasses,sys,time,yaml,numpy as np,jax,jax.numpy as jnp,aquakin,resource
from aquakin.plant import *
print(aquakin.__file__)
A=aquakin.load_model("asm1"); D=aquakin.load_model("adm1"); F=288.15; H=308.15
def tr(n,f):
    try: r=f()
    except Exception as e: r=f"{type(e).__name__}: {str(e)[:350]}"
    if r is not None: print(n,"|",r,flush=True)
def dig(n,T=H,m=D,**k): return ADM1DigesterUnit(n,m,volume=3400.,conditions={"T":T},**k)
def sl(m=D,Q=100.,T=F,**c): return m.influent({"X_ch":5.,**c},Q=Q,T=T)
def out(p,k,y=None,t=0.,params=None):
    p.check(); y=p.initial_state() if y is None else y; return p.outputs_at(t,y,params)[k] if params is not None else p.outputs_at(t,y)[k]
def rej(p,**k): o=out(p,("reject","out"),**k); return float(o.scalars["T"]),float(o.C[o.model.species_index["SALK"]])
def itf(m=D,a=A): return ADM1toASM1(m,a)
