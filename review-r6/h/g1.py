import json,sys,numpy as np,aquakin
sys.path.insert(0,'old')
from tests import golden_numbers as g
plant,y0,_=g._bsm1(); m=aquakin.load_model('asm1')
s=plant.steady_state(y0=y0,params=m.default_parameters())
rec=json.load(open('old/tests/golden/bsm1.json'))['steady']
rec={f'{u}.{x}':v for u,d in rec.items() for x,v in d.items()} if isinstance(next(iter(rec.values())),dict) else rec;nm=plant.state_names();names=[f'{u}.{x}' for u in nm for x in nm[u]]
r=dict(zip(names,np.asarray(s.state)))
w=sorted(((abs(r[k]-rec[k])/max(abs(rec[k]),1e-9),k,rec[k],float(r[k])) for k in rec if k in r),reverse=True)
print(len(rec),len(w),w[:3])
