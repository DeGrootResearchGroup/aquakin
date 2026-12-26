import sys,time,warnings,os,pickle; warnings.simplefilter("ignore")
import diffrax,jax,jax.numpy as jnp,numpy as np,aquakin; print(aquakin.__file__,flush=True)
from aquakin import *
STEPS=[]; _o=diffrax.diffeqsolve
def rec(a,b,c): STEPS.append((int(np.max(a)),int(np.max(b)),int(np.max(c))))
def wrap(*a,**k):
    s=_o(*a,**k); st=s.stats; jax.debug.callback(rec,st["num_steps"],st["num_accepted_steps"],st["num_rejected_steps"]); return s
diffrax.diffeqsolve=wrap
IC=lambda reuse=False,**k:IntegratorConfig(**({"reuse_jacobian":True} if reuse else {}),**k)
def go(f):
    STEPS.clear(); t=time.time()
    try: y=np.asarray(f()); jax.effects_barrier(); return y,(tuple(sum(s[i] for s in STEPS) for i in range(3)) if STEPS else ()),time.time()-t
    except Exception as e: return None,type(e).__name__+": "+str(e).split(".")[0][:90],time.time()-t
def err(y,r,rt,at): return np.abs(y-r)/(np.broadcast_to(np.asarray(at),r.shape)+rt*np.abs(r))
def line(n,rt,ref,D,R,at):
    s=f"{n:44s}{rt:7.0e} "
    es=[]
    for lab,(y,st,t) in(("def",D),("reuse",R)):
        if y is None: s+=f"| {lab} FAIL {st} {t:.1f}s "; es.append(None); continue
        if ref is None: s+=f"| {lab} noref {st} {t:.1f}s "; continue
        e=err(y,ref,rt,at); es.append(e.max()); s+=f"| {lab} max {e.max():9.3g} rms {np.sqrt((e**2).mean()):8.2g} {st} {t:.1f}s "
    f=""
    if len(es)==2:
        if es[1] is None and es[0] is not None: f=" <<< reuse fails"
        elif es[1] is not None and es[1]>10 and (es[0] is None or es[0]<10): f=" <<<<<<"
        elif es[1] is not None and es[0] is not None and es[1]>10 and es[1]>5*es[0]: f=" <<"
    print(s+f,flush=True)
