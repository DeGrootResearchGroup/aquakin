import battery as B,jax,numpy as np,jax.numpy as jnp,time,aquakin
from aquakin import IntegratorConfig
print(aquakin.__file__); p,_,u,s,o=B.C["bsm2"](); T=12.4; v0=jnp.asarray(o["params"]); p.initial_state(); j=p._state_layout[u][0]+p.units[u].model.species_index[s]; nm=p.parameter_names()
f=lambda v,rtol=1e-5,**k:p.solve((0,T),jnp.asarray([T]),params=v,y0=o["y0"],rtol=rtol,**k).state[-1,j]
t=time.time(); y=float(f(v0)); print("value",y,"%.0fs"%(time.time()-t),flush=True)
t=time.time(); g=np.asarray(jax.grad(f)(v0)); b=p._colored._adjoint_builder; e=g*np.asarray(v0)/y; top=np.argsort(-np.abs(np.nan_to_num(e)))[:4]; np.save("bsm2_g.npy",g)
print("n",b[3],"colours",b[1],b[2],p.colored_jacobian_decision(),"nan",np.isnan(g).any(),"elast GOT",np.round(e[top],5),[nm[i] for i in top],"%.0fs"%(time.time()-t),flush=True)
for i in top[:2]:
    h=1e-3; print("RIGHT fd",nm[i],(float(f(v0.at[i].multiply(1+h),1e-8))-float(f(v0.at[i].multiply(1-h),1e-8)))/2/h/y,flush=True)
t=time.time(); d=np.asarray(jax.grad(lambda v:f(v,integrator=IntegratorConfig(colored_jacobian=False)))(v0)); print("dense",np.round((d*np.asarray(v0)/y)[top],5),"worst",np.nanmax(np.abs((g-d)*np.asarray(v0)/y)),"%.0fs"%(time.time()-t),flush=True)
