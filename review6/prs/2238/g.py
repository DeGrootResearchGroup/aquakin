import warnings, numpy as np
from types import SimpleNamespace as N
from aquakin.integrate.profile import _profile_result
rng=np.random.default_rng(0); fa=mi=n=ok=0; worst=[]
from scipy.optimize import brentq
for t in range(6000):
  sk=rng.uniform(-3,3) if t%2 else rng.uniform(-12,12); f=lambda u:1.92*2*(np.exp(sk*u)-1-sk*u)/sk**2 if abs(sk)>1e-6 else 1.92*u*u
  try: lo=brentq(lambda u:f(u)-1.92,-60,0); hi=brentq(lambda u:f(u)-1.92,0,60)
  except Exception: continue
  w=hi-lo; h=w/rng.uniform(3,15); g=lo-rng.uniform(1,3)*h+h*np.arange(int((w+6*h)/h)+1); L=np.array([f(u) for u in g]); L=np.minimum(L,1e12)
  with warnings.catch_warnings(record=True) as c:
    warnings.simplefilter("always"); r=_profile_result("k",g,[N(loss=x) for x in L],1.92)
  low=(r.delta_loss<1.92).sum(); 
  if low<3 or None in r.ci: continue
  err=max(abs(r.ci[0]-lo),abs(r.ci[1]-hi))/w; n+=1
  if c and err<.02: fa+=1
  if not c and err>.05: mi+=1; worst.append((round(err,3),round(sk*w,1),int(low)))
print("grids",n,"warned though within 2%:",fa,"silent though off by >5%:",mi,sorted(worst)[-4:])
