"""F4: is the refusal the only fault? Skip it and look at the flows. RIGHT ras 3000, was 20, permeate 980, anoxic.out 4000."""
from rc import *
from aquakin.plant import recycle
recycle.RecycleResolver._refuse_closed_loops = lambda self, *a: None
import f4_mbr as f
p = f.build(3000.)
try:
    s = p.solve((0., .2)); print({k[0]+"."+k[1]: float(v.Q) for k, v in p.outputs_at(.2, s.state[-1]).items()})
except Exception as e: print(type(e).__name__, str(e)[:300])
