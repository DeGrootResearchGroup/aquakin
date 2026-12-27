"""False alarms of the note on sparse periods: none expected where every period holds two saves, one where it does not. And check_limit against an integral of my own."""
import warnings; warnings.simplefilter("ignore"); import numpy as np,aquakin
from aquakin.plant.performance import Limit,check_limit,limit_periods,sparse_periods
print(aquakin.__file__.split("/")[-3]); n=0; bad=[]
for D in (7.,14.,60.,100.,364.,609.):
  for step,nm in ((1/24,"1 h"),(1/96,"15 min"),(1.,"1 d"),(.5,"12 h"),(7.,"7 d")):
    for o in (0.,.3,100.,245.):
      k=int(round(D/step)); T={"linspace":np.linspace(o,o+D,k+1),"arange":o+np.arange(k+1)*step,"cumsum":o+np.cumsum(np.r_[0,np.full(k,step)]),"6 figures":np.array([float(f"{x:.6g}") for x in o+np.arange(k+1)*step]),"from hours":(np.linspace(o*24,(o+D)*24,k+1))/24}
      for how,t in T.items():
        if t.size<6 or np.any(np.diff(t)<=0): continue
        for P in (1/24,.25,1.,7.,30.):
            if P>D: continue
            for off in (0,1,3):          # a window that starts between, evaluate(window=)
                x=t[off:]; q=1000+200*np.sin(x); c=5+np.cos(3*x); L=Limit("e","SNH",9.,period=P); p=limit_periods(x,q,c,L); s=sparse_periods(x,p); n+=1; want=P<step*(1-1e-3)
                exact=int(np.floor((x[-1]-x[0])/P*(1+1e-9)+1e-9)); r=check_limit(x,q,c,L)
                if bool(s)!=want and not (how=="6 figures" and s<3): bad.append(("note",D,nm,o,how,P,off,s,len(p.bounds)))
                if len(p.bounds)!=max(exact,1): bad.append(("periods",D,nm,o,how,P,off,len(p.bounds),exact))
                i=np.random.default_rng(n).integers(len(p.bounds)); A,B=p.bounds[i]; z=np.unique(np.r_[A,x[(x>A)&(x<B)],B]); f=lambda y:np.trapezoid(np.interp(z,x,y),z); m=f(q*c)/f(q)
                if abs(m-p.means[i])>1e-6*m: bad.append(("mean",D,nm,o,how,P,off,i,m,p.means[i]))
from collections import Counter
print("cases",n,"wrong",len(bad),Counter(b[0]+" "+b[4] for b in bad)); [print("  ",b) for b in [b for b in bad if b[4]!="6 figures"][::5]]
