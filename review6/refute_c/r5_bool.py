"""cond_fn returning a bool. Right: ln(1/x)/k. Also direction, and whether anything warns."""
from m import *
m=mk(.1)
for rt in (1e-6,1e-10):
  r=aq.BatchReactor(m,aq.SpatialConditions(fields={}),settings=aq.SolverSettings(rtol=rt))
  for x in (.5,.05,.001):
    s=[T(lambda c=c:r.solve(Y,(0.,1000.),events=[aq.Event(cond_fn=c,terminal=True)])) for c in (lambda t,y,p:y[0]<x,lambda t,y,p:x-y[0])]
    print("rtol",rt,"P<",x,"bool stops",s[0].events_log[0][0],float(s[0].C[-1,0]),"| difference",s[1].events_log[0][0],"| right",np.log(1/x)/.1)
r=aq.BatchReactor(m,aq.SpatialConditions(fields={}))
for dn in (-1,0,1): print("bool, direction",dn,"non-terminal dose:",T(lambda:len(r.solve(Y,(0.,100.),events=[aq.Event(cond_fn=lambda t,y,p:y[0]<.5,direction=dn,apply=lambda t,y,p:y.at[1].add(1.))]).events_log)),"firings, right 1")
