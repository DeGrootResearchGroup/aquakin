"""Stages #2111's branch accepts: full Newton (fresh Jacobian, 60 iterations) from the accepted iterate gives the true stage solution."""
import jax,jax.numpy as jnp,numpy as np,sys
from common import *
import aquakin.integrate._solver as sv
from jax.flatten_util import ravel_pytree
from scipy.integrate import solve_ivp
REC=[]
old=sv.StageChord.terminate
def note(f,*a):
    if f: REC.append([np.asarray(x) for x in a])
def terminate(self,fn,y,args,options,state,tags):
    out=old(self,fn,y,args,options,state,tags)
    rate=state.diffsize/state.diffsize_prev; rem=state.diffsize*rate/jnp.abs(1-rate)
    ab=~jnp.any(jnp.asarray([jnp.any(a+b!=a) for a,b in zip(jax.tree.leaves(y),jax.tree.leaves(state.diff))]))
    fire=(state.step>=2)&ab&~sv._chord_small(state.diffsize)&~(rem<self.kappa)
    v,un=ravel_pytree(y)
    def g(v):
        r=fn(un(v),args); return ravel_pytree(r[0] if isinstance(r,tuple) and len(r)==2 else r)[0]
    def newt():
        def b(i,w): 
            d=jnp.linalg.solve(jax.jacfwd(g)(w),g(w)); return w-jnp.where(jnp.isfinite(d),d,0.)
        return jax.lax.fori_loop(0,60,b,v)
    w=jax.lax.cond(fire,newt,lambda:v)
    tolv=self.atol+self.rtol*jnp.abs(v)
    jax.debug.callback(note,fire,v,w,g(v),g(w),tolv,args[1],ravel_pytree(state.diff)[0])
    return out
if "-n" not in sys.argv: sv.StageChord.terminate=terminate
m=load_model_from_file("ramp.yaml"); c=m.default_conditions(); nm=list(m.parameters)
print([ (i,type(a)) for i,a in enumerate(())])
R=BatchReactor(m,c,settings=SolverSettings(rtol=1e-7,atol=1e-12,integrator=IntegratorConfig(max_steps=1500)))
g=np.random.default_rng(2)
for i in range(8):
    c0=10**g.uniform(-3,6); k=10**g.uniform(0,12); q=10**g.uniform(0,8); T=10**g.uniform(-1,2); B0,A0=[(0.,0.),(1e8,1.),(1e-8,1e5),(5.,5.)][i%4]
    p=np.zeros(3)
    for n,v in(("c0",c0),("k",k),("q",q)): p[[x.endswith(n) for x in nm]]=v
    REC.clear(); STEPS.clear()
    try: y=np.asarray(R.solve(jnp.asarray([A0,B0,0.]),(0.,T),params=jnp.asarray(p)).C[-1]); s="ok"
    except Exception as ex: y=None; s=type(ex).__name__
    jax.effects_barrier()
    f=lambda t,e:q*((c0*t+B0-c0/k+(A0-B0+c0/k)*np.exp(-min(k*t,700)))-e*e)
    ex=solve_ivp(f,(0,T),[0.],method="Radau",jac=lambda t,e:np.array([[-2*q*e[0]]]),rtol=1e-11,atol=1e-13).y[0,-1]
    print(f"case {i}: c0={c0:.4g} k={k:.4g} q={q:.4g} T={T:.4g} B0={B0} A0={A0}: {s} steps {STEPS[-1:]} E got {None if y is None else y[2]} right {ex}; branch {len(REC)}",flush=True)
    for v,w,gv,gw,t,h,d in REC[:400]:
        e=np.abs(v-w)/t
        if e.max()>1: print("    accepted slope",v,"true",w,"residual",gv,"->",gw,"tol",t,"weight",h,"last corr",d); break
    print("    stages off by more than 1 tolerance:",sum((np.abs(r[0]-r[1])/r[4]).max()>1 for r in REC))
