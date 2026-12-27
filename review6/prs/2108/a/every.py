"""Every state as the output in turn, RIGHT pattern: how many outputs pass the 1e-9 threshold under each choice of terms (one program, the output chosen by a weight vector)."""
import vjp,sys; from fa import *; vjp.patch(record=True); W=('J terms','+1e-4 kappa/dt','+kappa/dt','+system'); c=sys.argv[1]; rt=float(sys.argv[2]) if len(sys.argv)>2 else 1e-4
if c=='storm':
    import aquakin.plant.influent as I
    p=b1.build_bsm1_closed_loop(sensors='benchmark'); m=p.units['tank1'].model; p.add_influent('feed',I.load_bsm1_influent('storm',m)); y=bsm.bsm1_warm_start(p)
else: p,y,_=make(c); y=p.initial_state() if y is None else y
y=jnp.asarray(y); q=p.default_parameters(); te=jnp.array([.25,.5]); p._colored.adjoint_jacobian_builder(0.,rt,rt*1e-2,y0=y)
g=jax.jit(jax.grad(lambda z,w:jnp.sum(w*p.solve((0.,.5),te,params=z,y0=y,rtol=rt,atol=rt*1e-2,integrator=IntegratorConfig(colored_jacobian=True)).state[-1])))
n=y.size; Z=np.zeros((n,4)); St=np.zeros((n,4),int)
for i in range(n):
    vjp.REC.clear(); np.asarray(g(q,jnp.zeros(n).at[i].set(1.))); jax.effects_barrier(); A=np.array(vjp.REC)
    for h in range(4): a=A[:,2*h].argmax(); Z[i,h]=A[a,2*h]; St[i,h]=int(A[a,2*h+1])
nm=lambda v:colored._state_label(p,int(v))
for h,t in enumerate(W): o=np.argsort(-Z[:,h])[:4]; print(TREE,'##',c,f'rtol {rt:g}',t,'| outputs that alarm',int((Z[:,h]>1e-9).sum()),'of',n,'| above 1e-12:',int((Z[:,h]>1e-12).sum()),'| worst',[(nm(i),'at',nm(St[i,h]),f'{Z[i,h]:.1e}') for i in o],flush=True)
