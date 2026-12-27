"""Same physical tank on d / h / min / s and without a clock: other time_unit=, another stream, periods, time_above, percentile, BOD, windows, steady state, saved results."""
from common4 import *; import json,shutil,yaml
from pathlib import Path
import aquakin.plant.results as RR
def SOL(p,y): return PlantSolution(t=jnp.zeros(1),state=jnp.asarray(y)[None],plant=p,params=p.default_parameters()) 
m=model('g/m3'); ref={}
def L(*a,**k): return Limit(*a,**k)
def show(tag,v):
    v=json.dumps(v,default=lambda x:float(x)); print(f'  {tag}: {v}'[:420],flush=True)
for c,tu in(('d',None),('h',None),('h','d'),('d','h'),('min','h'),('s','d')):
    p=plant(m,c); k=PER[c]; ku=PER[tu] if tu else k
    y=dict(t_eval=jnp.asarray(TD*ku),rtol=1e-9,atol=1e-10); 
    if tu: y['time_unit']=tu
    s=p.solve((0.,4*ku),**y); print(TREE,c,'solved in',tu or c)
    per=2.*ku; ls=(L('effluent','A',140.,basis='load',period=per),L('t.out','COD',500.,basis='load',period=per),L('effluent','A',70.,basis='time_above',allowed=.3),L('effluent','A',90.,basis='percentile',q=95),L('effluent','A',90.,basis='max',period=per))+((L('effluent','S = 0.5*[A] + 0.5*[X]',230.,basis='load'),) if TREE!='base' else ())
    ev=p.evaluate(s,settings=EvaluationSettings(channels=('A','COD'),limits=ls,window=(0.,2.*ku)))
    show('window half: loads',{q:(round(e['load'],6),e['load_unit']) for q,e in ev.effluent.items()})
    ev=p.evaluate(s,settings=EvaluationSettings(channels=('A','COD'),limits=ls))
    show('loads',{q:(round(e['load'],6),e['load_unit']) for q,e in ev.effluent.items()}); show('limits',[(x.limit.basis,round(float(x.value),6),x.unit,bool(x.passed),round(float(x.margin),5),None if x.worst_start is None else round(float(x.worst_start)/ku,4),x.periods,round(float(x.time_over),5)) for x in ev.compliance]); show('notes',[n for n in ev.notes if 'limit' in n or 'clock' in n])
    f=Path(f'tmp/sv_{TREE}_{c}_{tu}'); shutil.rmtree(f,ignore_errors=True)
    try:
        s.save(f,streams=['t.out'],observables=[PlantObservable('t.out',('A','COD','Q'))]); st=yaml.safe_load((f/'statistics.yaml').read_text()); show('saved',{n:{g:{'load':{a:round(b,4) for a,b in x['load'].items() if a in('A','COD')},'u':{a:b for a,b in x.get('load_units',{}).items() if a in('A','COD')}} for g,x in t.get('streams',{}).items()} for n,t in st['tables'].items() if t.get('streams')})
    except Exception as e: print('  save ERR',type(e).__name__,str(e)[:200])
    z=p.steady_state(); z=SOL(p,z.state); ev=p.evaluate(z,settings=EvaluationSettings(channels=('A',),limits=(L('effluent','A',1.,basis='load'),))); st=p.stream(z,'effluent'); own=float(np.ravel(st.Q)[-1])*k*float(np.ravel(st.C_named('A'))[-1])/1000; show('steady',(ev.effluent['A']['load'],ev.effluent['A']['load_unit'],'own',own,[(x.value,x.unit) for x in ev.compliance]))
