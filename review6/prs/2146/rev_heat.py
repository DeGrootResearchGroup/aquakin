"""Alone: heat-balance tank that fills (feed 10, release 5) or starts above full: d(state at 30 s)/d(volume, release). RIGHT: central differences, and forward mode."""
from levels import *
FWD=aquakin.DifferentiationConfig(mode="forward",method="through_solve")
np.set_printoptions(precision=6,linewidth=160)
import sys
for tag,k,T in (("fills, 30 s",dict(output_flow=5.),30.),("fills, 6 s",dict(output_flow=5.),6.),("above full",dict(output_flow=5.,initial_fraction=1.),30.)):
  for heat in (True,False):
    p=build(size_parameters=True,temp=heat,T=295.,**k); q=p.default_parameters(); idx=jnp.array([p.parameter_index("store.volume"),p.parameter_index("store.output_flow")]); y0=p.initial_state()
    if heat: y0=y0.at[-1].set(280.)
    for rt in (1e-6,1e-9):
        f=lambda x,**kk:p.solve((0.,T),params=q.at[idx].set(x),y0=y0,t_eval=jnp.array([0.,T]),rtol=rt,atol=rt*.1,**kk).state[-1]
        x=q[idx]; J=np.array([(f(x.at[i].set(x[i]*(1+1e-4)))-f(x.at[i].set(x[i]*(1-1e-4))))/(2e-4*x[i]) for i in range(2)]).T
        if rt==1e-6: print("##",tag,"heat balance" if heat else "algebraic","FD d/dvolume",J[:,0],"d/drelease",J[:,1])
        print("   rtol",rt,"reverse",np.asarray(jax.jacrev(f)(x)).T.round(6).tolist()); 
        if rt==1e-6: print("   forward",np.array([np.asarray(jax.jvp(lambda z:f(z,diff=FWD),(x,),(jnp.eye(2)[i],))[1]) for i in range(2)]).round(6).tolist(),flush=True)
