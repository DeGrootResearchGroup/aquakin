"""vmap, events and an SBR with the reverse check (weight 1e-4 on kappa/dt): warnings with a right and with a missing entry; 0/0 columns (S and its feed 0, nothing reads it)."""
import vjp,sys; vjp.patch(sysw=1e-5)
from small import *; KEEP[0]=True
for lab,dr in(('right pattern',[]),('missed (M,X)',[(M,X)])):
    R=[]
    for ic in(CY,DN):
        DROP[:]=dr; p=mk(inner()); q=p.default_parameters(); y=p.initial_state().at[Sx].set(0.)
        p._colored.adjoint_jacobian_builder(0.,1e-7,1e-9,y0=y) if ic is CY else None
        f=lambda z:p.solve((0.,3.),jnp.array([3.]),params=z,y0=y,rtol=1e-7,atol=1e-9,integrator=ic).state[-1,M]
        with collect_warnings() as w: g=np.asarray(jax.jit(jax.vmap(jax.grad(f)))(jnp.stack([q,1.1*q,.5*q]))); jax.effects_barrier()
        R.append((g,len([1 for e in w if 'sparsity pattern' in e['message']])))
    print(TREE,'vmap of 3,',lab,'largest relative error',f'{np.max(abs(R[0][0]-R[1][0]))/np.max(abs(R[1][0])):.1e}','warnings',R[0][1],flush=True)
DROP.clear()
