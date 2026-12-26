"""Setting `length` on a reactor is silently ignored -- and compiles the old geometry into the process-wide solver cache under
the new length's key, so a reactor BUILT CORRECTLY with that length afterwards returns the old length's answer.
Right: the same reactor built and solved before the edit (run first here, then cleared), plus closed form for the PFR."""
from common import *
from aquakin.integrate import _cache
m=fx("dose_decay"); S=SolverSettings(rtol=1e-8); one=SpatialConditions.uniform(f=1.)
D=lambda L:DispersedFlowReactor(m,one,AxialGeometry(L,20),.5,dispersion=.2,inlet={"A":1.},settings=S)
g=lambda r:float(r.steady_state().C[0,0]); h=lambda r:float(r.solve(jnp.zeros(2),(0.,15.)).C[-1,0])
right=(h(D(8.)),g(D(8.))); _cache._SOLVER_CACHE.clear()
a=D(5.); h(a); a.length=8.
print("dispersed flow, edited 5 -> 8: transient, steady",h(a),g(a)); print("   a NEW reactor built with length 8:",h(D(8.)),g(D(8.)),"right",right)
prof=np.array([0.,4.,0.,0.,0.]); c=SpatialConditions(fields={"f":jnp.asarray(prof)})
P=lambda L:PlugFlowReactor(m,c,3,L,.5,settings=S); q=lambda r:float(r.solve(jnp.array([1.,0.])).C[-1,0])
ex=lambda L:float(np.exp(-.1/.5*4*L/4))        # integral of the triangular lamp profile
a=P(5.); a5=q(a); a.length=8.; print("PFR with a lamp profile, edited 5 -> 8:",q(a),"unedited",a5); print("   a NEW PFR built with length 8:",q(P(8.)),"right",ex(8.))
