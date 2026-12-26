from common import *
import time
d,_=load(); f=mean_feed(d)
for ideal in (True,False):
  for k in (150.,250.,350.):
    t0=time.time(); p=build(f,aquakin.Aeration(kla=k,**AIR),ideal=ideal)
    try:
        r=p.steady_state(); n=p.named_state(r.state)['basin']; s=sst(p,r.state); ev=p.evaluate(s)
        e=s.stream('effluent')
        print(ideal,k,r.converged,r.method,{a:round(float(b),2) for a,b in n.items()},'SRT',ev.sludge,'effTSS',ev.effluent['TSS'],round(time.time()-t0))
    except Exception as ex: print(ideal,k,type(ex).__name__,str(ex)[:600])
print(p.check().summary())
