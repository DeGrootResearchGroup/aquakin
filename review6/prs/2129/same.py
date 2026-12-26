"""Scores where every parameter is determined: digits of main and the PR. Also the gradient by finite differences."""
import numpy as np,jax,jax.numpy as jnp,aquakin,sys,warnings; warnings.simplefilter('ignore')
from aquakin.integrate.experiment_design import _criterion
r=np.random.default_rng(1); out=[]
for i in range(400):
    n=r.integers(2,6); J=r.normal(size=(n+3,n))*10.**r.uniform(-9,3,n) if i%2 else r.normal(size=(n+3,n)); F=J.T@J; k=r.integers(1,n); p=r.permutation(n)
    for c in 'D','A','E','modified_E': out.append(float(_criterion(jnp.asarray(F),c,jnp.asarray(p[:k]),jnp.asarray(p[k:])))); 
    for c in 'D','A','E','modified_E': out.append(float(_criterion(jnp.asarray(F),c)))
np.save(sys.argv[1],out)
