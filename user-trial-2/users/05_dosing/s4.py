import time
from plant05 import *
p=make(); t=time.time()
y0=a2o_warm_start(p); print(p.named_state(y0)["aer3"])
te=jnp.array([0,5,10,20,30,45,60,90,120,160,200.])
sol=p.solve(t_span=(0.,200.),t_eval=te,y0=y0); print(time.time()-t)
e=p.stream(sol,"aer3.out")
for s in("SPO4","SNO3","SNH4","XPAO","XPP","XPHA","XAUT","XH","SALK","XTSS"): print(s,[round(float(x),4) for x in e.C_named(s)])
