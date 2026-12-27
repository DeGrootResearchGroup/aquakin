import warnings; warnings.simplefilter('ignore')
import aquakin as A,jax.numpy as jnp,numpy as np,inspect
from tests import conftest
m=A.load_model_from_file(str(conftest.FIXTURES/'simple_model.yaml')); c=m.default_conditions(); P=m.default_parameters()
print(inspect.signature(A.BiofilmReactor.steady_state))
def mk(M): return A.BiofilmReactor(m,c,area_per_volume=100.,thickness=1e-3,n_layers=3,diffusivity=1e-4,boundary_layer=1e-4,fixed_mask=jnp.array(M),dilution_rate=5.,)
C0=jnp.array([1.,.1])
def ss(r):
    x=r.steady_state(C0,P); return np.asarray(getattr(x,'profile',getattr(x,'state',getattr(x,'C',None))))
r=mk([True,True]); a=ss(r); r.fixed_mask=[False,False]; b=ss(r); print('after edit against built',np.abs(b-ss(mk([False,False]))).max(),'moved',np.abs(b-a).max())
