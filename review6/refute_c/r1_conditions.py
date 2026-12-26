"""reactor.conditions assigned with another number of locations, or with the same number. PFR closed form
exp(-k/u * integral w dx) of a piecewise-linear w; dispersed flow: cells solved as a linear system with own upwind-free check =
a reactor built that way."""
from m import *
m=mk(cond=True); S=aq.SolverSettings(rtol=1e-9); C=lambda *w: aq.SpatialConditions(fields={"w":jnp.array(w,float)})
P=lambda c,mm=m: aq.PlugFlowReactor(mm,c,5,6.,2.,settings=S); q=lambda r:T(lambda:float(r.solve(Y).C[-1,0]))
ex=lambda *w: np.exp(-.2/2*(6.*w[0] if len(w)==1 else np.trapezoid(w,np.linspace(0,6,len(w)))))
a=P(C(1)); print("uniform",q(a),ex(1)); a.conditions=C(3); print("same count, w 1->3:",q(a),"right",ex(3))
a=P(C(1,2,3)); q(a); a.conditions=C(3,0,1); print("3 nodes -> other 3 nodes:",q(a),"right",ex(3,0,1))
for first in (True,False):
    mm=mk(cond=True); a=P(C(1),mm)
    if first: q(a)
    a.conditions=C(1,5,5,1); print("1 -> 4 nodes, solved before:",first,q(a),"right",ex(1,5,5,1))
    print("   then new reactor with the 4 nodes",q(P(C(1,5,5,1),mm)),"new uniform:",q(P(C(1),mm)),"right",ex(1))
mm=mk(cond=True); a=P(C(1,5,5,1),mm); a.conditions=C(1); print("4 nodes -> 1:",q(a),"right",ex(1)); print("   NEW reactor built with 4 nodes:",q(P(C(1,5,5,1),mm)),"right",ex(1,5,5,1))
mm=mk(cond=True); a=P(C(1,2,3),mm); a.conditions=C(1,5,5,1); print("3 -> 4 nodes:",q(a),"right",ex(1,5,5,1))
B=aq.BatchReactor(m,C(1),settings=S); B.conditions=C(2); print("batch 1->2:",float(B.solve(Y,(0.,5.)).C[-1,0]),np.exp(-2)); B.conditions=C(1,4); print("batch given 2 locations:",T(lambda:float(B.solve(Y,(0.,5.)).C[-1,0])),"constructor:",T(lambda:str(aq.BatchReactor(m,C(1,4)))[:20]))
D=lambda c:aq.DispersedFlowReactor(m,c,aq.AxialGeometry(6.,12),2.,dispersion=.3,inlet={"P":1.},settings=S)
d=lambda r:T(lambda:float(r.solve(jnp.zeros(2),(0.,40.)).C[-1,0]))
a=D(C(1)); print("dispersed uniform",d(a)); a.conditions=C(1,5,5); print("   assigned 3 locations for 12 cells:",d(a),"constructor:",T(lambda:D(C(1,5,5))))
full=C(*np.linspace(0,4,12)); a.conditions=full; print("   assigned 12 for 12:",d(a),"built that way",d(D(full)))
