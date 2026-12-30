"""Are stages accepted whose own equation is not solved? Residual h*(k - f(t, base + h g k)) of each accepted stage in the state's tolerance, with the matrix's age."""
import aquakin.integrate.reused_jacobian as rj, aquakin.integrate._solver as sv, jax, jax.numpy as jnp, numpy as np, sys
LOG=[]
def note(ok,r,k,gu,d,n): 
    if ok: LOG.append((np.asarray(r),np.asarray(k),np.asarray(gu),float(d),int(n)))
o=rj._iterated
def it(residual,rf,start,guess,*,skip):
    k,state,ok=o(residual,rf,start,guess,skip=skip); jax.debug.callback(note,ok,residual(k),k,guess,state.diffsize,state.step); return k,state,ok
rj._iterated=it
DLOG=[]
def dn(ok,r,y): 
    if ok: DLOG.append((np.asarray(r),np.asarray(y)))
ot=sv.StageChord.terminate
def term(self,fn,y,args,options,state,tags):
    out=ot(self,fn,y,args,options,state,tags)
    if isinstance(args,tuple):
        r=fn(y,args); r=r[0] if isinstance(r,tuple) else r; jax.debug.callback(dn,out[0]&(out[1]==__import__("optimistix").RESULTS.successful),r,y)
    return out
sv.StageChord.terminate=term
from stuck import *
te=np.sort(np.concatenate([[25.],np.linspace(45,100,30)]))
for Ks,s in((1e-13,.5),(1e-11,.5),(1e-15,.5),(1e-13,.1)):
    for r in(False,True):
        LOG.clear(); DLOG.clear(); y,R,a=run(Ks,50.,s,2.,1e-4,None,r,te); jax.effects_barrier()
        if y[0] is None: print(Ks,r,y[1]); continue
        L=LOG if r else DLOG
        # A's slope residual relative to supply (2 per day): 0 = solved, 0.5 = stage says uptake and supply balance when they do not
        q=[abs(float(x[0][0])) for x in L]; w=int(np.argmax(q))
        print(f"Ks={Ks:g} s={s} reuse={r}: max err {err(y[0],R,1e-4,np.maximum(a,3e-13)).max():.4g} steps {y[1]}; accepted stages {len(L)}; largest residual in dA/dt {q[w]:.4g} (slopes {np.asarray(L[w][1])}); stages with residual>0.01: {sum(x>.01 for x in q)}",(L[w][3:] if r else ""),flush=True)
