"""esdirk / implicit Euler discrete adjoints vs FD of LSODA, t0 != 0, time-dependent field; and the tanks condition gradient with no zero field."""
from nlref import *
from sweep_sens import FD,rel,cT
P=jnp.asarray(P0); y0=np.array([1.,0.,.3]); te=np.array([2.,2.5,6.,12.]); g=lambda t:1+jnp.sin(t)
c=lambda t:{"f":jnp.asarray([g(t)])}
rh=lambda t,y,p:M.dCdt(y,p,c(t),0)
J=np.stack([(ref(y0,2.,te,P0+h,lambda t:1+np.sin(t))-ref(y0,2.,te,P0-h,lambda t:1+np.sin(t)))/(2*h.max()) for h in np.diag(1e-4*P0)],-1)
for o in (3,5):
  for lm in (False,True):
    f=lambda p:aquakin.esdirk_adjoint_solve(rh,jnp.asarray(y0),p,(2.,12.),jnp.asarray(te),order=o,rtol=1e-8,atol=1e-10,time_dependent=True,low_memory=lm)
    print("esdirk",o,lm,rel(jax.jacrev(f)(P),J))
f=lambda p:aquakin.implicit_euler_adjoint_solve(rh,jnp.asarray(y0),p,(2.,12.),jnp.asarray(te),rtol=1e-6,atol=1e-9,time_dependent=True,max_steps=100000)
print("implicit Euler (first order)",rel(jax.jacrev(f)(P),J))
T=TanksInSeries(M,cT,4,5.,inlet={"A":1.,"B":.2,"C":.1},settings=SolverSettings(rtol=1e-9)); v=np.array([1.,.3,2.,.5])
S=lambda f:SpatialConditions(fields={"f":f}); print("tanks d/d f",rel(jax.jacrev(lambda f:T.steady_state(conditions=S(f),tol=1e-11).C[0])(jnp.asarray(v)),FD(lambda f:T.steady_state(conditions=S(f),tol=1e-12).C[0],v)))
