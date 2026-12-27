import warnings,sys,copy,time,pathlib,tempfile,shutil
import numpy as np,jax,jax.numpy as jnp,aquakin
from aquakin.plant import *
from aquakin.plant.bsm import *
from aquakin.plant.bsm import bsm1 as B1
from aquakin import DifferentiationConfig,OptimizerConfig,IntegratorConfig
FEED={"SI":30.0,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.0}
plain=aquakin.load_model("asm1"); 
def bs(): return aquakin.load_model("asm1",parameter_set="bsm")
def b1(m=None,T=None,closed=False,**k):
    m=m or plain; p=(B1.build_bsm1_closed_loop if closed else build_bsm1)(m,**k); p.add_influent("feed",m.influent(FEED,Q=18446.,**({} if T is None else {"T":T}))); return p
def rec(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: r=f()
        except Exception as e: r=e
    return r,[x for x in w if "hold at" in str(x.message)],[str(x.message)[:150] for x in w if "hold at" not in str(x.message)]
def W(tag,f,want,show=lambda r:""):
    t=time.time(); r,w,o=rec(f); n=len(w); ok="" if (n>0)==bool(want) else "  <<<<"
    print(f"[{time.time()-t:.0f}s] {tag}: {n} warnings (want {'some' if want else 'none'}){ok}",("RAISED "+type(r).__name__+" "+str(r)[:250]) if isinstance(r,Exception) else show(r),(w[0].filename.split("/")[-1]+":"+str(w[0].lineno)+" "+str(w[0].message)[:170]) if w else "","| other:" if o else "",[x[:90] for x in o[:2]],flush=True); return r
snh=lambda s:round(float(s.C_named("tank5","SNH")) if np.ndim(s.C_named("tank5","SNH"))==0 else float(np.asarray(s.C_named("tank5","SNH"))[-1]),4)
def ssn(p,**k): x=p.steady_state(**k); return float(p.named_state(x.state)["tank5"]["SNH"]) if isinstance(p.named_state(x.state)["tank5"],dict) else x
