"""Assigning `reactor.conditions` (a public setter) with another number of locations: the constructor refuses or handles it, the
setter does not. Right: closed form exp(-k * integral of f / u), and a fresh reactor built with those conditions."""
from common import *
from aquakin.integrate import _cache
m=fx("dose_decay"); S=SolverSettings(rtol=1e-8); one=SpatialConditions.uniform(f=1.)
prof=jnp.array([1.,4.,4.,4.,1.]); c=SpatialConditions(fields={"f":prof}); y=jnp.array([1.,0.]); I=lambda f:np.trapezoid(f,np.linspace(0,5,len(f)))
q=lambda r:tryit(lambda:float(r.solve(y).C[-1,0])); P=lambda c:PlugFlowReactor(m,c,3,5.,.5,settings=S)
ex=lambda f:float(np.exp(-.1/.5*I(np.asarray(f))))
a=P(one); q(a); a.conditions=c; print("PFR built uniform, solved, then given a 5-point profile:",q(a),"right",ex(prof))
s=tryit(lambda:a.solve_sensitivity(y,params=m.default_parameters(),sens_params=[0])[0].C[-1,0]); print("   its solve_sensitivity:",s)
_cache._SOLVER_CACHE.clear()
a=P(one); a.conditions=c; print("same, not solved before:",q(a))
_cache._SOLVER_CACHE.clear()
a=P(c); a.conditions=one; print("PFR built with the profile, then given uniform conditions:",q(a),"right",ex([1.,1.])); print("   a NEW PFR built with the profile:",q(P(c)),"right",ex(prof))
_cache._SOLVER_CACHE.clear()
for lab,mk in (("dispersed 20 cells",lambda c:DispersedFlowReactor(m,c,AxialGeometry(5.,20),.5,dispersion=.2,inlet={"A":1.},settings=S)),("tanks, 4",lambda c:TanksInSeries(m,c,4,10.,inlet={"A":1.},settings=S))):
    f=lambda r:tryit(lambda:float(r.steady_state().C[0,0])); a=mk(one); u=f(a)
    three=SpatialConditions(fields={"f":jnp.array([1.,4.,4.])}); a.conditions=three
    print(lab,"assigned a 3-location profile f=[1,4,4]:",f(a),"uniform f=1 gives",u,"| constructor:",tryit(lambda:mk(three)),"| conditions= override:",tryit(lambda:mk(one).steady_state(conditions=three)))
