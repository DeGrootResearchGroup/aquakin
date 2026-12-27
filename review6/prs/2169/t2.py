"""fixed_mask assigned on a built BiofilmReactor in every way the solves are cached. RIGHT: a reactor built with that mask."""
import warnings; warnings.simplefilter('ignore')
import os,copy,aquakin as A,jax,jax.numpy as jnp,numpy as np
from tests import conftest
T=os.environ['TREE']; m=A.load_model_from_file(str(conftest.FIXTURES/'simple_model.yaml')); n=m.n_species; print(T,m.species)
c=m.default_conditions()
def mk(mask,**k): return A.BiofilmReactor(m,c,**{**dict(area_per_volume=100.,thickness=1e-3,n_layers=3,diffusivity=1e-4,boundary_layer=1e-4,fixed_mask=jnp.array(mask)),**k})
C0=jnp.array([1.,.1][:n]); tt=(0.,5.); P=m.default_parameters()
from aquakin.integrate._config import _clone_reactor
M0,M1,M2=[True,True],[False,True],[False,False]; r=mk(M0); r.solve(C0,tt); q=_clone_reactor(r); q.fixed_mask=M1; r.fixed_mask=M2; print('clone',np.abs(np.asarray(q.solve(C0,tt).profile)-np.asarray(mk(M1).solve(C0,tt).profile)).max(),np.abs(np.asarray(r.solve(C0,tt).profile)-np.asarray(mk(M2).solve(C0,tt).profile)).max(),flush=True)
try: r=mk(M0); ss=lambda r:np.asarray(r.steady_state(C0).profile if hasattr(r.steady_state(C0),'profile') else r.steady_state(C0).C); x=ss(r); r.fixed_mask=M1; print(T,'steady_state',np.abs(ss(r)-ss(mk(M1))).max(),'moved',np.abs(ss(r)-x).max())
except Exception as e: print(T,'steady',type(e).__name__,str(e)[:150])
