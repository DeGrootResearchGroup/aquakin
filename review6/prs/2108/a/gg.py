"""grad(grad) and vmap through the public solve, right pattern and one entry missed (own colour), against the dense route and differences of the dense gradient."""
from small import *; KEEP[0]=True
for lab,dr in(('right pattern',[]),('missed (M,X)',[(M,X)])):
    o={}
    for nm,ic in(('col',CY),('dense',DN)):
        DROP[:]=dr; p=mk(inner()); q=p.default_parameters(); y=p.initial_state(); i=p.parameter_index('trace.kx')
        if ic is CY: p._colored.adjoint_jacobian_builder(0.,1e-7,1e-9,y0=y)
        f=lambda v:p.solve((0.,3.),jnp.array([3.]),params=q.at[i].set(v),y0=y,rtol=1e-7,atol=1e-9,integrator=ic).state[-1,M]
        for k,h in(('grad(grad)',lambda:jax.grad(jax.grad(f))(q[i])),('jit grad(grad)',lambda:jax.jit(jax.grad(jax.grad(f)))(q[i])),('jacfwd(grad)',lambda:jax.jacfwd(jax.grad(f))(q[i])),('vmap grad',lambda:jax.jit(jax.vmap(jax.grad(f)))(q[i]*jnp.array([1.,1.1,.5]))),('vmap grad(grad)',lambda:jax.vmap(jax.grad(jax.grad(f)))(q[i]*jnp.array([1.,1.1])))):
            with collect_warnings() as W:
                try: v=np.asarray(h()); jax.effects_barrier()
                except Exception as e: v=type(e).__name__+' '+str(e)[:110]
            o[nm,k]=(v,len([1 for e in W if 'sparsity pattern' in e['message']]))
        if nm=='dense': g=jax.grad(f); FD=(float(g(q[i]+1e-4))-float(g(q[i]-1e-4)))/2e-4
        DROP.clear()
    for k in('grad(grad)','jit grad(grad)','jacfwd(grad)','vmap grad','vmap grad(grad)'): print(TREE,lab,k,'coloured',o['col',k],'dense',o['dense',k][0],'| differences of dense grad',round(FD,6) if 'grad(grad)' in k or 'fwd' in k else '',flush=True)
