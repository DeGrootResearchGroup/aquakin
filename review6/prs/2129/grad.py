import numpy as np,jax,jax.numpy as jnp,aquakin,warnings; warnings.simplefilter('ignore')
from aquakin.integrate.experiment_design import _criterion
r=np.random.default_rng(2); print(aquakin.__file__)
A,B=r.normal(size=(8,5)),r.normal(size=(8,5)); I=np.zeros((8,5)); I[:5,:5]=np.eye(5)
def J(th,kind,sc):
    M=jnp.asarray(A)+th*jnp.asarray(B) if kind[0]!='I' else jnp.asarray(I)*(1+th)+0*th
    if 'I' in kind: M=M.at[5,0].set(.3+th).at[5,2].set(.5).at[5,3].set(.5)
    if 'c0' in kind: M=M.at[:,2].set(0)
    if 'c=d' in kind: M=M.at[:,3].set(M[:,2])
    if 'e=c+d' in kind: M=M.at[:,4].set(M[:,2]+M[:,3])
    if 'cde0' in kind: M=M.at[:,2:].set(0)
    return M*jnp.asarray(sc)
sub,nui=jnp.array([0,1]),jnp.array([2,3,4]); worst=0
for sc in ([1]*5,[1,1,1e-9,1e3,1],[1e-4,10,1e6,1,1e-6]):
  for kind in ('full','c0','c=d','e=c+d','cde0','I','I c0','I c=d','I cde0'):
    for c in ('D','A','E','modified_E'):
        f=lambda th:_criterion((lambda j:j.T@j)(J(th,kind,sc)),c,sub,nui); x=.1; g=float(jax.grad(f)(x)); h=1e-4; fd=float((-f(x+2*h)+8*f(x+h)-8*f(x-h)+f(x-2*h))/(12*h)); e=abs(g-fd)/max(abs(fd),1e-3*abs(float(f(x))),1e-300)
        worst=max(worst,e if np.isfinite(e) else 9e9)
        if not e<1e-5: print(sc,kind,c,'value',float(f(x)),'grad',g,'FD',fd)
print('worst rel',worst)
