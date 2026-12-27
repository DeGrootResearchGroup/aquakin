import warnings; warnings.simplefilter("ignore")
import sys,hashlib,time,numpy as np,jax,jax.numpy as jnp,aquakin,resource
from aquakin.plant import *
from aquakin.plant.bsm import *
from aquakin.utils.composition import nitrogen_forms
print(aquakin.__file__,flush=True)
BASE=dict(SS=69.5,SF=39.5,SA=30.,XS=202.32,XI=51.2,SI=30.,SNH=31.56,SNH4=31.56,SND=6.95,XND=10.59,XB_H=28.17,XH=28.17,XB_A=.1,XA=.1,XAUT=.1,XB_AOB=.1,XB_NOB=.1,XAOB=.1,XNOB=.1,SPO4=8.)
def ox(m): return next(s for s in ("SO","SO2","S_O") if s in m.species_index)
def alk(m):
    for a in ("SALK","SHCO"):
        if a in m.species_index: u=m.species_units[a]; return {a:.007 if "kmol" in u else 7.}
    return {}
def tr(n,f):
    try: r=f()
    except Exception as e: r=f"{type(e).__name__}: {str(e)[:420]}"
    if r is not None: print(n,"|",r,flush=True)
def build(m,**k):
    o=ox(m); air={f"tank{i}":Aeration(kla=240.,species=o) for i in (3,4)}; air["tank5"]=bsm1_do_aeration(species=o)
    k.setdefault("aeration",air); p=build_bsm1_closed_loop(m,**k); return feed(p,m)
def feed(p,m,extra={}):
    c={s:v for s,v in {**BASE,**alk(m),**extra}.items() if s in m.species_index}
    c0=dict(zip(m.species,np.asarray(m.concentrations(c,base="zero"))))
    # XTSS states: model computes nothing; give them the solids sum if the model holds one
    for t in ("XTSS","XSS"):
        if t in c0: c0[t]=.75*(202.32+51.2)+.9*28.17
    p.add_influent("feed",InfluentSeries.constant(m,Q=18446.,**c0)) if False else p.add_influent("feed",InfluentSeries.constant(m,Q=18446.,**{k:float(v) for k,v in c0.items()}))
    return p
