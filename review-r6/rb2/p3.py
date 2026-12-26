import sys,numpy as np,aquakin
from aquakin.integrate import profile as P
s=open("p1.py").read(); a=s.index('print("analytic scan'); exec(s[:a])
for sig in (.1,.05,.02):
    t,y,L,k,ci=mk(sig)
    for g in (np.geomspace(.01,1,9),np.geomspace(k/10,k*10,9),np.geomspace(k/10*1.2,k*12,9),k*np.linspace(.2,2.1,9)):
        l=np.array([L(x) for x in g]); print(sig,"opt %.5f true %.5f %.5f"%(k,*ci),"got",P._interp_ci(g,l-l.min(),1.92))
