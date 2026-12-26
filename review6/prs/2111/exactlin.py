"""Take rounding out of the stage's linear solve as #2070 proposes: a state whose matrix row is only its diagonal is solved directly."""
import jax,jax.numpy as jnp,optimistix as optx,equinox as eqx
from jax.flatten_util import ravel_pytree
import aquakin.integrate._solver as sv
def step(self,fn,y,args,options,state,tags):
    fx,aux=fn(y,args); f,_=ravel_pytree(fx); v,un=ravel_pytree(y)
    def g(w):
        r=fn(un(w),args); return ravel_pytree(r[0])[0]
    A=jax.lax.stop_gradient(jax.jacfwd(g)(v))
    dg=jnp.diag(A); only=jnp.all((A-jnp.diag(dg))==0,axis=1); x=jnp.where(only,f/dg,f)
    B=jnp.where(only[:,None],jnp.eye(A.shape[0]),A); z=jnp.linalg.solve(B,x); z=jnp.where(only,f/dg,z)
    new=v-z; d=self.norm(z/(ravel_pytree(jax.tree.map(lambda a:self.atol+self.rtol*jnp.abs(a),un(new)))[0]))
    st=eqx.tree_at(lambda s:(s.diff,s.diffsize,s.diffsize_prev,s.step),state,(un(z),d,state.diffsize,state.step+1))
    return un(new),st,aux
sv.StageChord.step=step
