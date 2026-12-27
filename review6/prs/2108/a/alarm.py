"""Thickener loop (26 states), plain jax.grad with colored_jacobian=True. 1. Is the pattern right? the dense Jacobian at states along the run and random ones must have no entry outside it. 2. Does the gradient of one state warn? 3. With the repair off (pattern_miss.repaired returns its first argument) the coloured gradient must equal the dense one: then the alarm is false. PATTERN_MISMATCH is not touched."""
import sys; from sweep import *; from aquakin.integrate import pattern_miss as P
p,y=get(sys.argv[1] if len(sys.argv)>1 else 'thickener'); q=p.default_parameters(); n=y.size; tt=jnp.linspace(0,.5,6); D=IntegratorConfig(colored_jacobian=False); C=IntegratorConfig(colored_jacobian=True)
s=p.solve((0.,.5),tt,params=q,y0=y,rtol=1e-8,atol=1e-10); p._colored.adjoint_jacobian_builder(0.,1e-6,1e-8,y0=y); pat=np.asarray(p._colored._adjoint_builder[4].pattern)[:n,:n]>0
g=np.random.default_rng(0); J=jax.jit(jax.jacfwd(lambda x:p.derivative(x,t=.3,params=q))); miss=0; big=0.
for x in[*np.asarray(s.state),*[np.asarray(y)*10**g.uniform(-1,1,n) for _ in range(10)]]:
    A=np.asarray(J(jnp.asarray(x))); o=(A!=0)&~pat; miss+=o.sum(); big=max(big,np.abs(A[o]).max(initial=0)/np.abs(A).max())
print(TREE,'entries of the dense Jacobian outside the pattern, 16 states:',int(miss),f'largest {big:.1e} of the largest entry')
keep=P.repaired
for i in(0,1,2,4,7):
    f=lambda z,ic:p.solve((0.,.5),jnp.array([.5]),params=z,y0=y,rtol=1e-6,atol=1e-8,integrator=ic).state[-1,i]; R=[]
    for on in(True,False):
        P.repaired=keep if on else (lambda swept,again:swept)
        jax.clear_caches()
        with collect_warnings() as W: R.append(np.asarray(jax.grad(f)(q,C))); jax.effects_barrier()
        if on: w=[e['message'].split('sets ')[1][:14] for e in W if 'sparsity pattern' in e['message']]
    P.repaired=keep; d=np.asarray(jax.grad(f)(q,D)); e=lambda a:f'{np.max(abs(a-d))/np.max(abs(d)):.1e}'
    print(TREE,'output',colored._state_label(p,i),'warns',w,'| against dense: as it is',e(R[0]),'| repair off',e(R[1]),flush=True)
