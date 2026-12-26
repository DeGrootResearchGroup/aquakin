"""Doses at awkward times. RIGHT: closed form of A'=-kA with +1 doses (superposition)."""
import warnings; warnings.simplefilter("ignore")
import aquakin,jax,jax.numpy as jnp,numpy as np; print(aquakin.__file__)
from aquakin import *
m=load_model_from_file('/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/simple_model.yaml')
FAST=load_model_from_file('/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/simple_model.yaml')
add=lambda y,t=None,a=None:y.at[0].add(1.)
def ap(t,y,args): return y.at[0].add(1.)
def go(lab,T,times,k=None,te=None,t0=0.,order=3,ev=None):
    p=m.default_parameters(); k=k or 1./T; p=p.at[0].set(k); times=np.array(times,float); te=np.array(te if te is not None else [t0+T],float)
    r=BatchReactor(m,m.default_conditions() if m.conditions_required==[] else SpatialConditions.uniform(1,T=293.15),settings=SolverSettings(rtol=1e-8,atol=1e-12,integrator=IntegratorConfig(order=order)))
    f=lambda t:np.exp(-k*(t-t0))+sum(np.exp(-k*(t-s)) for s in times if s<=t and s<=t0+T)
    try: g=np.asarray(r.solve(jnp.array([1.,0.]),(t0,t0+T),jnp.asarray(te),params=p,events=ev or [Event(at_times=list(times),apply=ap)]).C[:,0]); s=str(np.round(g,7))
    except Exception as e: s=f"{type(e).__name__}: {str(e)[:150]}"
    print(f"{lab:44s} GOT {s} RIGHT {np.round([f(t) for t in te],7)}",flush=True)
for T in(1e-9,1e-6,1.,30.,86400.,1e7):
    go(f"T={T:g} mid",T,[.3*T]); go(f"T={T:g} at 0",T,[0.]); go(f"T={T:g} at end",T,[T]); go(f"T={T:g} 3 doses",T,[.2*T,.2000001*T,.7*T],te=[.1*T,.2*T,.5*T,T])
    go(f"T={T:g} dose close to 0/end",T,[1e-7*T,(1-1e-7)*T],te=[0.,.5*T,T]); go(f"T={T:g} two events same time",T,[.5*T,.5*T],ev=[Event(at_times=[.5*T],apply=ap),Event(at_times=[.5*T],apply=ap)])
    go(f"T={T:g} order5 te a rounding off",T,[.3*T],te=[np.nextafter(.3*T,0),np.nextafter(.3*T,T*2),T],order=5)
go("repeated in one list T=1",1.,[.5,.5]); go("almost equal 1e-10 T=1",1.,[.5,.5+1e-10]); go("almost equal 1e-10 T=10",10.,[.5,.5+1e-10]); go("almost equal 1e-8 T=1",1.,[.5,.5+1e-8]); go("almost equal .01 T=1e7",1e7,[5e6,5e6+.001]); go("almost equal 1 s T=1e7",1e7,[5e6,5e6+1.])
go("te .01 before dose T=.1",.1,[.05],te=[.05-1e-11,.05,.1]); go("far from zero T=1 t0=1e6",1.,[1e6+.3],te=[1e6+.2,1e6+1.],t0=1e6); go("far T=1e-6 t0=1e6",1e-6,[1e6+5e-7],t0=1e6); go("T=1/86400 day",1/86400.,[.2/86400,.6/86400])
go("te rounding from dose T=.7",.7,[.1+.2],te=[.3,.7]); go("te=dose sums T=.007",.007,[.001+.002],te=[.003,.007]); go("T=.05, te off by 1e-16",.05,[.1*.3],te=[.03,.05])
