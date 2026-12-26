"""length edited on a reactor: its own answer, and that of a second reactor BUILT with the new length afterwards. Reference: the same
reactor on a separate copy of the model (shares no compiled solve), and for the PFR the closed form."""
from m import *
S=aq.SolverSettings(rtol=1e-9); L0,L1=6.,9.
w=np.array([0.,5.,0.,0.]); field=aq.SpatialConditions(fields={"w":jnp.asarray(w)}); one=aq.SpatialConditions.uniform(w=1.)
P=lambda m,L,c=field:aq.PlugFlowReactor(m,c,5,L,2.,settings=S); q=lambda r:float(r.solve(Y).C[-1,0]); ex=lambda L:np.exp(-.1*np.trapezoid(w,np.linspace(0,L,4)))
Df=lambda m,L:aq.DispersedFlowReactor(m,one,aq.AxialGeometry(L,12),2.,dispersion=.3,inlet={"P":1.},settings=S); d=lambda r:float(r.solve(jnp.zeros(2),(0.,40.)).C[-1,0])
m=mk(cond=True); a=P(m,L0,one); q(a); a.length=L1; print("PFR uniform conditions, edited: got",q(a),"right",np.exp(-.1*L1))
for solved_first in (True,False):
    m=mk(cond=True); a=P(m,L0); solved_first and q(a); a.length=L1; print("PFR profile, solved before edit:",solved_first,"edited got",q(a),"right",ex(L1),"| NEW reactor of length",L1,q(P(m,L1)))
    m=mk(cond=True); a=Df(m,L0); solved_first and d(a); a.length=L1; print("dispersed, edited got",d(a),"right",d(Df(mk(cond=True),L1)),"old length",d(Df(mk(cond=True),L0)),"| NEW:",d(Df(m,L1)))
m=mk(cond=True); print("order reversed (right reactor solved first):",d(Df(m,L1)),end=" "); a=Df(m,L0); a.length=L1; print("edited then gives",d(a))
m=mk(cond=True); a=Df(m,L0); d(a); a.velocity=4.; b=aq.DispersedFlowReactor(mk(cond=True),one,aq.AxialGeometry(L0,12),4.,dispersion=.3,inlet={"P":1.},settings=S); print("dispersed velocity edit",d(a),"right",d(b))
if hasattr(a,"residence_time"): pass
t=aq.TanksInSeries(m,one,4,10.,inlet={"P":1.},settings=S); d(t); t.residence_time=20.; print("tanks residence_time edit",d(t),"right",float(aq.TanksInSeries(mk(cond=True),one,4,20.,inlet={"P":1.},settings=S).solve(jnp.zeros(2),(0.,40.)).C[-1,0]))
