"""Every shipped model: dC/dt at random states bit-identical between trees (saved); the Jacobian by each species where that species is exactly 0 (others at default) = one-sided difference from above; the whole state at 0; and at default concentrations bit-identical."""
import warnings; warnings.simplefilter('ignore'); import sys,numpy as np,jax,jax.numpy as jnp,aquakin; TREE=aquakin.__file__.split('/')[-3]; out={}
import glob,os; names=sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.dirname(aquakin.__file__)+'/models/*.yaml')); print(TREE,len(names))
for n in names:
    try: m=aquakin.load_model(n)
    except Exception as e: print(TREE,n,'LOAD',str(e)[:100]); continue
    p=m.default_parameters(); c={k:jnp.asarray([v]) for k,v in m._condition_defaults.items()}; f=jax.jit(lambda C:m.dCdt(C,p,c,0)); J=jax.jit(jax.jacfwd(lambda C:m.dCdt(C,p,c,0))); Jr=jax.jit(jax.jacrev(lambda C:m.dCdt(C,p,c,0)))
    C=np.asarray(m.default_concentrations()); g=np.random.default_rng(0); R=[C,C*0,*[C*10**g.uniform(-2,2,C.size)*(g.random(C.size)>.3) for _ in range(6)],-.01*C,C*g.choice([1,-1e-3],C.size)]; out[n+' f']=np.stack([np.asarray(f(jnp.asarray(x))) for x in R]); out[n+' J']=np.asarray(J(jnp.asarray(C)))
    bad=[]; rv=0
    for lab,B in(('alone',C),('mixed',R[3]),('all zero',C*0)):
        for i in range(C.size):
            x=B.copy(); x[i]=0.; j=np.asarray(J(jnp.asarray(x)))[:,i]; s=max(abs(C[i]),1e-6); F=lambda h:np.asarray(f(jnp.asarray(np.where(np.arange(C.size)==i,h,x)))); f0=F(0.); h=s*1e-6; d1=(F(h)-f0)/h; h2=h/10; d2=(F(h2)-f0)/h2; d=2*d2-d1 if 0 else d2; scale=np.maximum(np.abs(d),np.abs(j)); noise=1e-15*np.abs(f0).max()/h2*50+np.abs(d1-d2)*3+1e-9*scale.max(); e=np.abs(j-d); k=int(np.argmax(e-noise-1e-3*scale)); 
            if (e-noise-1e-3*scale)[k]>0 or not np.isfinite(j).all(): bad.append((lab,m.species[k]+' by '+m.species[i],float(f'{j[k]:.4g}'),float(f'{d[k]:.4g}')))
        a,b=np.asarray(J(jnp.asarray(B))),np.asarray(Jr(jnp.asarray(B))); rv=max(rv,np.nanmax(np.abs(a-b))/max(np.nanmax(np.abs(a)),1e-300))
    print(f'{TREE} {n}: species {C.size}, wrong Jacobian columns at 0: {len(bad)} {bad[:4]} | forward against reverse {rv:.0e}',flush=True)
np.savez('m_'+TREE,**out)
