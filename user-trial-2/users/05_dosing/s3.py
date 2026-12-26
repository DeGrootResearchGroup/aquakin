import time
from plant05 import *
p=make(); print(p.check())
t=time.time()
ss=p.steady_state(y0=a2o_warm_start(p)); print(time.time()-t, type(ss),[n for n in dir(ss) if n[0]!='_'])
sol=aquakin.PlantSolution(t=jnp.zeros(1),state=ss.state[None,:],plant=p,params=p.default_parameters())
e=p.stream(sol,"effluent"); print({s:round(float(e.C_named(s)[-1]),3) for s in M.species})
print(p.named_state(ss.state)["aer3"]); print(p.named_state(ss.state)["anaer2"]); 
ev=p.evaluate(sol); print(ev.effluent); print(ev.sludge); print(ev.energy); print(ev.notes)
print(p.mass_balance(sol)); print(p.sludge_age(sol))
