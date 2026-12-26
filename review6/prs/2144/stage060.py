"""One ordinary-looking batch, default solver: supply 1 + 0.1*max(t-50,0) g/m3/d against uptake 2*A/(1e-13+A). RIGHT: A = 0.05*(t-60)^2 after t=60; at t=70 it is 5."""
import warnings; warnings.simplefilter("ignore")
import sys
from stuck import *
te=np.array([60.5,61.,62.,64.,70.,80.,100.])
for t1,s,V in((50.,.1,2.),(50.,.5,2.),(20.,3.,5.)):
  for lk in(-15,-14,-13,-12,-11,-10):
    for rt,at in((1e-4,None),(1e-6,None),(1e-4,1e-3)):
        y,R,a=run(10.**lk,t1,s,V,rt,at,False,te); f=np.inf if y[0] is None else err(y[0],R,rt,a).max()
        print(f"Ks=1e{lk} t1={t1:g} s={s} V={V:g} rtol {rt:g} atol {at}: "+(f"max err {f:9.3g} tol; A(last) got {y[0][-1,0]:.6g} right {R[-1,0]:.6g} {y[1]}" if y[0] is not None else y[1]),flush=True)
