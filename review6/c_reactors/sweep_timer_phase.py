"""First upward crossing of sin(2 pi (t-a)/P) for many phases a: silent outcomes other than t = a?"""
from nlref import *
import collections
r=BatchReactor(M,M.default_conditions()); base=np.array([.3,4.,0.,1.])
for P in (10.,30.,100.):
  for order in (3,5):
    r.order=order
    ev=[Event(cond_fn=lambda t,y,p:jnp.sin(2*jnp.pi*(t-p[3])/P),direction=1,terminal=True,name="x")]
    c=collections.Counter(); ex=[]
    for a in np.linspace(.02,.98,40)*P:
        p=base.copy(); p[3]=a
        s=tryit(lambda:r.solve(jnp.array([1.,0.,0.]),(0.,400.),params=jnp.asarray(p),events=ev))
        if isinstance(s,str): c["raised"]+=1; continue
        if not s.events_log: c["MISSED ALL"]+=1; ex.append((round(a,2),None)); continue
        t=s.events_log[0][0]; per=(t-a)/P
        k="right" if abs(t-a)<1e-3 else ("LATE by whole periods" if abs(per-round(per))<1e-4 else "WRONG DIRECTION/time"); c[k]+=1
        if k!="right": ex.append((round(a,2),round(t,2)))
    print("period",P,"order",order,dict(c),ex[:6],flush=True)
