"""Steady states and implicit gradients (params, conditions, inlet) vs long transient and its FD."""
from sweep_sens import FD,rel,D,B,cT
from nlref import *
P=jnp.asarray(P0); tight=SolverSettings(rtol=1e-9,atol=1e-12,integrator=IntegratorConfig(order=5))
con={"A":1.0,"B":.2,"C":.1}; y0=jnp.array([1.,0.,.3])
for cj in (False,True):
  for lab,mk in (("disp",lambda s:DispersedFlowReactor(M,SpatialConditions.uniform(f=1.7),AxialGeometry(4.,12),1.,dispersion_number=.1,inlet=con,settings=s)),("tanks",lambda s:TanksInSeries(M,cT,4,5.,inlet=con,settings=s))):
    s=SolverSettings(rtol=1e-9,integrator=IntegratorConfig(colored_jacobian=cj)); r=mk(s)
    a=r.steady_state(tol=1e-11); b=r.solve(y0,(0.,2000.)); print(lab,cj,"state",rel(a.profile,np.asarray(b.profile)),bool(a.converged))
    J=FD(lambda p:mk(tight).solve(y0,(0.,300.),params=p).C[0]); print("  params",rel(jax.jacrev(lambda p:r.steady_state(params=p,tol=1e-11).C[0])(P),J), "transient AD",rel(jax.jacrev(lambda p:r.solve(y0,(0.,300.),params=p).C[0])(P),J))
    f0=np.asarray(r.conditions.fields["f"]); 
    Jc=FD(lambda f:mk(tight).solve(y0,(0.,300.),conditions=SpatialConditions(fields={"f":f})).C[0],np.where(f0==0,1e-9,f0)); print("  cond",rel(jax.jacrev(lambda f:r.steady_state(conditions=SpatialConditions(fields={"f":f}),tol=1e-11).C[0])(jnp.asarray(np.where(f0==0,1e-9,f0))),Jc))
    v=np.array([1.,.2,.1]); Ji=FD(lambda c:mk(tight).solve(y0,(0.,300.),inlet=c).C[0],v); print("  inlet",rel(jax.jacrev(lambda c:r.steady_state(c,tol=1e-11).C[0])(jnp.asarray(v)),Ji))
    if lab=="disp":
        full=np.r_[P0,.1]; Jf=FD(lambda p:mk(tight).solve(y0,(0.,300.),params=p).C[0],full); print("  disp no.",rel(jax.jacrev(lambda p:r.steady_state(params=p,tol=1e-11).C[0])(jnp.asarray(full)),Jf))
r=B(SolverSettings(rtol=1e-9)); a=r.steady_state(y0,P,rtol=1e-11); b=B(tight).solve(y0,(0.,2000.)); print("biofilm",rel(a.profile,np.asarray(b.profile)))
J=FD(lambda p:B(tight).solve(y0,(0.,300.),params=p).C[0]); print(" params",rel(jax.jacrev(lambda p:r.steady_state(y0,p,rtol=1e-11).C[0])(P),J))
Jc=FD(lambda f:B(tight).solve(y0,(0.,300.),conditions=SpatialConditions(fields={"f":f})).C[0],np.array([1.7])); print(" cond",rel(jax.jacrev(lambda f:r.steady_state(y0,P,conditions=SpatialConditions(fields={"f":f}),rtol=1e-11).C[0])(jnp.array([1.7])),Jc))
