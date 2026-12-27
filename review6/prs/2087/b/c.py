"""Shared: two-species model (A decays to B at k=0.1/d), step counter, right answer by direct convolution."""
import warnings; warnings.simplefilter("ignore")
import os,sys,time,tempfile,numpy as np,jax,jax.numpy as jnp,diffrax
STEPS=[]; _d=diffrax.diffeqsolve
def cnt(*a,**k):
    s=_d(*a,**k)
    try: jax.debug.callback(lambda n,r:STEPS.append((int(n),int(r))),s.stats["num_steps"],s.stats["num_rejected_steps"])
    except Exception: pass
    return s
diffrax.diffeqsolve=cnt
import aquakin
from aquakin import *; from aquakin.plant import *
IC=IntegratorConfig; TREE=os.environ["TREE"]; print(aquakin.__file__)
def tiny(clock="d",k=.1):
    t=f"""model: {{name: tiny, version: '1.0', description: x, references: []}}
species:
  - {{name: A, description: A, units: g/m3, default_concentration: 0.0}}
  - {{name: B, description: B, units: g/m3, default_concentration: 0.0}}
conditions:
  - {{name: T, description: T, units: K, default: 293.15}}
reactions:
  - name: r
    description: r
    rate: "k*[A]"
    parameters:
      k: {{value: {k!r}, units: "{clock}-1", bounds: [1.0e-9, 1.0e3]}}
    stoichiometry: {{A: -1, B: 1}}
"""
    p=os.path.join(tempfile.mkdtemp(),"t.yaml"); open(p,"w").write(t); return aquakin.load_model_from_file(p)
step=lambda x:np.where(x>=0,1.,0.)   # the value on the switch itself is irrelevant
ENV=dict(step=step,mod=np.mod,floor=np.floor,sin=np.sin,cos=np.cos,abs=np.abs,min=np.minimum,max=np.maximum,exp=np.exp,pi=np.pi,sqrt=np.sqrt)
def conv(text,t0,T,lam,D,n=6_000_000,scale=1.,**c):
    """A(T) of dA/dt = D*f(t) - lam*A from 0 at t0, midpoint rule over the last 40/lam."""
    a=max(t0,T-40/lam); h=(T-a)/n; s=a+(np.arange(n)+.5)*h
    return float(np.sum(D*np.broadcast_to(eval(text.replace("^","**"),{},ENV|c|{"t":s*scale}),s.shape)*np.exp(-lam*(T-s)))*h)
def tank(m,D=5.,unit="d"):
    P=Plant("w",time_unit=unit); P.add_unit(CSTRUnit("a",m,volume=100.,input_port_names=["in"],conditions={"T":293.15})); return P
def y0(P): return jnp.zeros_like(P.initial_state())
def run(P,span,te=None,**k):
    STEPS.clear(); t=time.time()
    try: s=P.solve(span,t_eval=jnp.asarray([span[0],span[1]] if te is None else te,float),y0=y0(P),**k); r=np.asarray(s.state); jax.effects_barrier()
    except Exception as e: return f"{type(e).__name__}: {str(e)[:130]}",None,time.time()-t
    return r,(STEPS[-1] if STEPS else None),time.time()-t
def rep(lab,r,right,st,dt,tol=3e-3):
    if isinstance(r,str): print(f"{TREE:7s}{lab:78s} {r}",flush=True); return
    e=abs(r-right)/max(abs(right),1e-6); print(f"{TREE:7s}{lab:78s} got {r:.6g} right {right:.6g} {'OK' if e<tol else 'WRONG'} {e:.1e} steps {st} {dt:.0f}s",flush=True)
