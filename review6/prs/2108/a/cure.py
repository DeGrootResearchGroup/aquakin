"""trace.py with the trial step the size of the state itself (1 only where the state is exactly 0)."""
from trace_ import *
from aquakin.integrate import pattern_miss as P
def td(y):
    bits=jax.lax.bitcast_convert_type(jnp.sum(y).astype(jnp.float64),jnp.uint32); key=jax.random.fold_in(jax.random.fold_in(jax.random.key(0),bits[0]),bits[1]); d=jax.random.uniform(key,y.shape,y.dtype,-1.,1.); return (d+jnp.where(d<0,-.5,.5))*jnp.where(y==0,1.,jnp.abs(y))
P._trial_direction=td
for sc in(1.,1e-8,1e-10,1e-12):
    p,f,q,c,w=grad(sc,IntegratorConfig(colored_jacobian=True)); _,_,_,d,_=grad(sc,IntegratorConfig(colored_jacobian=False)); print(TREE,'step |y|: M ~',sc,'largest error',f'{np.max(abs(c-d))/np.max(abs(d)):.1e}','warnings',len(w),flush=True)
