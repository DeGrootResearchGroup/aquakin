import sys,time,warnings,pickle
warnings.simplefilter("ignore")
import jax,jax.numpy as jnp,numpy as np
import aquakin; print(aquakin.__file__,flush=True)
import aquakin.integrate.forward_solve as fs
from aquakin.plant import *
from aquakin.plant import PlantSensitivitySettings as PS
STEPS=[]; _o=fs._integrate
def wrap(*a,**k):
    r=_o(*a,**k); s=r[1]; jax.debug.callback(lambda *x:STEPS.append(tuple(int(v) for v in x)),*s); return r
fs._integrate=wrap
OUT={}
SIDE='main' if '/main/' in aquakin.__file__ else 'pr'
def run(name,f,rep=True):
    STEPS.clear(); t=time.time()
    try:
        v=np.asarray(f()); jax.effects_barrier(); n=list(STEPS); t1=time.time()-t; t2=0
        if rep: t=time.time(); f(); t2=time.time()-t
        OUT[name]=(v,n,t2); print(f"{name:45s} steps(att,acc,nonconv,errrej)={n[:1]} first={t1:.1f}s again={t2:.3f}s",flush=True); return v
    except Exception as e:
        OUT[name]=(None,type(e).__name__,0); print(f"{name:45s} FAIL {time.time()-t:.1f}s {type(e).__name__}: {str(e)[:200]!r}",flush=True)
def err(a,b,rt,at):
    if a is None or b is None: return np.nan
    return float(np.max(np.abs(a-b)/(np.broadcast_to(np.asarray(at),a.shape)+rt*np.abs(b))))
def save(tag): pickle.dump(OUT,open(f"{tag}_{SIDE}.pkl","wb"))
def I(**k): return aquakin.IntegratorConfig(max_steps=k.pop("max_steps",300000),**k)
