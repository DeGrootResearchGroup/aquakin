import floor; from sweep import *
W={'AD':[0.,''],'SYS':[0.,'']}
def run(c,step=1,rt=1e-6,order=3,scale=1.,T=.5):
    p,y=get(c); q=p.default_parameters(); y=jnp.asarray(y)*scale; n=y.size; p._colored.adjoint_jacobian_builder(0.,rt,rt*1e-2,y0=y); t0=time.time()
    G=jax.jit(jax.grad(lambda z,w:jnp.sum(w*p.solve((0.,T),jnp.array([T/2,T]),params=z,y0=y,rtol=rt,atol=rt*1e-2*scale,integrator=IntegratorConfig(order=order,colored_jacobian=True)).state[-1]))); r=[]
    L=lambda i:colored._state_label(p,int(i))
    for i in range(0,n,step):
        floor.REC.clear(); np.asarray(G(q,jnp.zeros(n).at[i].set(1.))); A=floor.take(); a,b=A[:,0].argmax(),A[:,2].argmax(); r.append((A[a,0],L(i),L(A[a,1]),A[a,4],A[b,2],L(A[b,3]),A[b,4],A[:,5].max(),A[:,7].max()))
    Z=np.array([(x[0],x[4],x[7]) for x in r]); u,v=r[int(Z[:,0].argmax())],r[int(Z[:,1].argmax())]
    Q=max(x[8] for x in r); print(f"{TREE} NOISE {c} rtol {rt:g} order {order} x{scale:g}: outputs {len(r)}, over 1e-9 of own terms {(Z[:,2]>1e-9).sum()} | AD largest {u[0]:.1e} (output {u[1]}, at {u[2]}, dt {u[3]:.0e}), median {np.median(Z[:,0]):.0e} | SYS largest {v[4]:.1e} (output {v[1]}, at {v[5]}, dt {v[6]:.0e}), median {np.median(Z[:,1]):.0e} | off/own terms where off > 1e-15 AD floor: {Q:.1e} {time.time()-t0:.0f}s",flush=True); jax.clear_caches()
for a in sys.argv[1:]:
    c,*o=a.split(':')
    try: run(c,**eval('dict('+','.join(o)+')'))
    except Exception as e: print(TREE,a,type(e).__name__,str(e)[:200],flush=True)
