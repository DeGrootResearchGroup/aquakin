import sys; sys.argv=sys.argv[:1]
from own import *
p=plant(Plain("g",M)); y=lambda p:[round(float(v),4) for v in p.solve((0.,1.),t_eval=te).state[-1][:2]]
a=y(p); q=copy.copy(p); q.units=dict(p.units); q.units["g"]=Plain("g",M,.9); print("orig",a,"| copy.copy with another unit: solve",y(q),"compile",y(q.compile()) if HAS else "-","RIGHT",y(plant(Plain("g",M,.9))),"| orig again",y(p))
