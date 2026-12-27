"""An hourly plant whose model is in mg/L (= g/m3). RIGHT: load of A = my own trapezoid of Q[m3/d]*C = 147.088 kg/d, as the same model in g/m3 gives; a limit of 140 kg/d is exceeded."""
from common4 import *
for u in('g/m3','mg/L','gCOD/L'):
    m=model(u,u!='gCOD/L' or True)
    for c in('d','h'):
        p=plant(m,c,1e-3 if 'g'==u[0] and u.endswith('/L') else 1.); s=solve(p,c); e=p.evaluate(s,settings=EvaluationSettings(channels=('A',))).effluent['A']; r=mine(p,s,c,{'A':1.})
        try: l=p.evaluate(s,settings=EvaluationSettings(channels=('A',),limits=(Limit('effluent','A',140.,basis='load'),))); q=[(round(float(x.value),3),x.unit,bool(x.passed)) for x in l.compliance]
        except Exception as x: q=f'{type(x).__name__}: {x}'
        print(TREE,u,c,'RIGHT per day',round(r,3),'x model unit x m3 | GOT load',round(e['load'],3),repr(e['load_unit']),'mean',round(e['mean'],3),e['unit'],'| load limit:',q)
