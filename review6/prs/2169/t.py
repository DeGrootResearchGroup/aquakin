"""fixed_mask assigned on a built BiofilmReactor in every way the solves are cached. RIGHT: a reactor built with that mask."""
import warnings; warnings.simplefilter('ignore')
import os,copy,aquakin as A,jax,jax.numpy as jnp,numpy as np
from tests import conftest
T=os.environ['TREE']; m=A.load_model_from_file(str(conftest.FIXTURES/'simple_model.yaml')); n=m.n_species; print(T,m.species)
c=m.default_conditions()
def mk(mask,**k): return A.BiofilmReactor(m,c,**{**dict(area_per_volume=100.,thickness=1e-3,n_layers=3,diffusivity=1e-4,boundary_layer=1e-4,fixed_mask=jnp.array(mask)),**k})
C0=jnp.array([1.,.1][:n]); tt=(0.,5.); P=m.default_parameters()
def ans(r): 
    s=r.solve(C0,tt); g=jax.grad(lambda p:jnp.sum(r.solve(C0,tt,params=p).profile[-1]))(P); return np.r_[np.asarray(s.profile[-1]).ravel(),np.asarray(g)]
M0,M1,M2=[True,True],[False,True],[False,False]
R={str(M):ans(mk(M)) for M in (M0,M1,M2)}
def ok(nm,r,M):
    try: d=np.abs(ans(r)-R[str(M)]).max(); print(T,nm,'OK' if d<1e-12 else f'WRONG by {d:.3g}',flush=True)
    except Exception as e: print(T,nm,type(e).__name__,str(e)[:140],flush=True)
r=mk(M0); ans(r); r.fixed_mask=M1; ok('assign after solve',r,M1); r.fixed_mask=M0; ok('assign back',r,M0)
r=mk(M0); ans(r); a=copy.copy(r); a.fixed_mask=M1; r.fixed_mask=M2; ok('copy.copy: copy gets one mask',a,M1); ok('copy.copy: original gets another',r,M2)
r=mk(M0); ans(r); a=copy.deepcopy(r); a.fixed_mask=M1; r.fixed_mask=M2; ok('deepcopy copy',a,M1); ok('deepcopy original',r,M2)
r=mk(M0); ans(r); r.fixed_mask=np.array(M1); ok('numpy',r,M1); r.fixed_mask=[0,0]; ok('ints',r,M2)
for nm in ('with_conditions','at_conditions','clone'):
    if hasattr(r,nm): print('has',nm)
from aquakin.integrate._config import _clone_reactor
r=mk(M0); ans(r); q=_clone_reactor(r); q.fixed_mask=M1; r.fixed_mask=M2; ok('clone gets one',q,M1); ok('its original another',r,M2)
try: r=mk(M0); ss=lambda r:np.asarray(r.steady_state(C0).profile if hasattr(r.steady_state(C0),'profile') else r.steady_state(C0).C); x=ss(r); r.fixed_mask=M1; print(T,'steady_state',np.abs(ss(r)-ss(mk(M1))).max(),'moved',np.abs(ss(r)-x).max())
except Exception as e: print(T,'steady',type(e).__name__,str(e)[:150])
