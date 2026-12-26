import sys,time,warnings,json
warnings.simplefilter("ignore")
import diffrax,jax,jax.numpy as jnp,numpy as np
import aquakin; print(aquakin.__file__,flush=True)
from aquakin import *
STEPS=[]
_o=diffrax.diffeqsolve
def rec(a,b,c): STEPS.append((int(np.max(a)),int(np.max(b)),int(np.max(c))))
def wrap(*a,**k):
    s=_o(*a,**k); st=s.stats
    jax.debug.callback(rec,st["num_steps"],st["num_accepted_steps"],st["num_rejected_steps"]); return s
diffrax.diffeqsolve=wrap
OUT={}
def run(name,f,nt=True):
    STEPS.clear(); t=time.time()
    try:
        v=np.asarray(f()); jax.effects_barrier(); n=list(STEPS); t1=time.time()-t
        t=time.time(); f(); t2=time.time()-t
        OUT[name]=(v,n,t2); print(f"{name:55s} steps={n[:3]} first={t1:.1f}s again={t2:.3f}s |v|={np.linalg.norm(v):.6g}",flush=True)
    except Exception as e:
        OUT[name]=(None,str(type(e).__name__),0); print(f"{name:55s} FAIL {type(e).__name__}: {str(e)[:160]!r}",flush=True)
def save(tag):
    import pickle,os
    pickle.dump(OUT,open(f"{tag}_{'main' if '/main/' in aquakin.__file__ else 'pr'}.pkl","wb"))
def S_(rtol,atol=None,**k): return SolverSettings(rtol=rtol,atol=atol,integrator=IntegratorConfig(max_steps=20000,**k))
