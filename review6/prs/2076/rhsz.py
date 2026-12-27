"""Every unit kind and shipped plant: Jacobian of the plant's RHS by each state that is exactly 0, against one-sided differences from above."""
import sys; sys.path.insert(0,'/tmp/claude-0/s/258095737608/scratchpad/r6/prs/lfg'); from plants import *
def go(k):
    r=make(k); p=r[0] if isinstance(r,tuple) else r; y0=np.asarray(p.initial_state()).astype(float); v=p.default_parameters(); 
    names=[None]*len(y0)
    for u,(o,n) in p._state_layout.items():
        sp=list(getattr(getattr(p.units[u],'model',None),'species',[])) 
        for i in range(n): names[o+i]=f'{u}.{sp[i%len(sp)] if sp else ""}#{i}'
    f=jax.jit(lambda y:p._rhs(jnp.asarray(.3),y,v)); jv=jax.jit(jax.jacfwd(lambda y:p._rhs(jnp.asarray(.3),y,v))); rng=np.random.default_rng(3)
    cases={'start':y0,'third zero':np.where(rng.random(y0.size)<.33,0.,y0),'no XB_A':np.where([any(q in n for q in('XB_A#','XAUT','.XA#')) for n in names],0.,y0)}
    for c,y in cases.items():
        if c=='third zero': # keep volumes
            pass
        J=np.asarray(jv(jnp.asarray(y))); f0=np.asarray(f(jnp.asarray(y))); bad=[]; Z=np.flatnonzero(y==0.); 
        for i in Z:
            d=[]
            for h in(1e-5,1e-6,1e-7): q=y.copy(); q[i]=h; d.append((np.asarray(f(jnp.asarray(q)))-f0)/h)
            noise=1e-15*(np.abs(f0)+1)/1e-6*50; e=np.abs(J[:,i]-d[1])-5*np.abs(d[1]-d[0])-3*np.abs(d[2]-d[1])-noise-1e-4*np.abs(d[1]).max()*1e-1
            for j in np.flatnonzero(e>1e-6): bad.append((abs(J[j,i]-d[1][j])/max(abs(d[1]).max(),1e-9),f'{names[j]} by {names[i]}: {J[j,i]:.4g} right {d[1][j]:.4g}'))
        bad.sort(reverse=True); print(f'{TREE} {k} {c}: zeros {len(Z)} wrong {len(bad)} nan {int(np.isnan(J).sum())} {[f"{a:.1e} {b}" for a,b in bad[:4]]}',flush=True)
for k in sys.argv[1:] or KINDS:
    try: go(k)
    except Exception as e: print(TREE,k,'ERR',type(e).__name__,str(e)[:150],flush=True)
    jax.clear_caches()
