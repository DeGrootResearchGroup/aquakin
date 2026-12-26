"""A state event whose condition is past the threshold for a while. When is it seen? Right: it opens at t=lo, always (arithmetic).
Order 3 / 5, no grid / dense grid / dtmax; also a condition of the STATE, not of time."""
from m import *
m=mk(.1); S=lambda o=3,**k:aq.SolverSettings(integrator=aq.IntegratorConfig(order=o,**k))
def go(lo,hi,o=3,n=None,cond=None,end=3000.,**k):
    r=aq.BatchReactor(m,aq.SpatialConditions(fields={}),settings=S(o,**k))
    c=cond or (lambda t,y,p:jnp.minimum(t-lo,hi-t))
    return T(lambda:[(round(t,3),n_) for t,n_ in r.solve(Y,(0.,end),None if n is None else jnp.linspace(0,end,n),events=[aq.Event(cond_fn=c,direction=1,apply=lambda t,y,p:y.at[1].add(5.),name="open")]).events_log])
for lo,hi in ((495.,505.),(400.,600.),(300.,1000.)):
    print(f"open {lo}-{hi}: no grid",go(lo,hi),"| t_eval every 1 s, order 3",go(lo,hi,n=3001),"| same, order 5",go(lo,hi,5,3001),"| dtmax=5:",go(lo,hi,dtmax=5.))
# state condition, reactor active: intermediate-like pulse. y1 climbs with a time event dose and is consumed
