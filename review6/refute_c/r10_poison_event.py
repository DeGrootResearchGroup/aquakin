"""Same-instance check that order=5 + dense grid is the only grid protection; order 5 error removed by dtmax?"""
from m import *
m=mk(.1); tr=np.log(1/.3)/.1
for dt in (None,1.,.1):
    r=aq.BatchReactor(m,aq.SpatialConditions(fields={}),settings=aq.SolverSettings(rtol=1e-8,integrator=aq.IntegratorConfig(order=5,dtmax=dt)))
    s=r.solve(Y,(0.,30.),events=[aq.Event(cond_fn=lambda t,y,p:y[0]-.3,direction=-1,terminal=True)]); print("order 5 rtol 1e-8 dtmax",dt,"event time off",s.events_log[0][0]-tr)
