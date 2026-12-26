"""Form round trip: every kind, every setting given a valid-looking value -> rows -> read back."""
import copy, json, traceback
from aquakin.plant.catalog import catalog, shipped_models
from aquakin_ui.catalog import Catalog
from aquakin_ui.document import Flowsheet, Unit
from aquakin_ui import forms
from tests.ui.inprocess import InProcessWorker
w=InProcessWorker()
c=Catalog(catalog(),shipped_models())
cache={}
def mi(n):
    if n not in cache:
        try: cache[n]=w.request('model',name=n,path=None)
        except Exception as e: cache[n]=None
    return cache[n]
def val(s,sp):
    t=s['type']
    if t=='number': return 1234.5678901234
    if t=='integer': return 7
    if t=='boolean': return True
    if t=='choice': return s['choices'][-1]
    if t=='model': return 'asm1'
    if t in('port_name',): return 'px_'+s['name']
    if t=='port_names': return ['pa','pb']
    if t=='species_list': return ['XS','XI']
    if t=='species': return 'SO'
    if t=='conditions': return {'T':288.15}
    if t=='aeration': return {'kla':240.1,'do_sat':9.0,'species':'SO','stripped':{'SNH':0.9},'alpha':.6}
    if t=='scheduled_number': return '18446 + clip(t, 0, 1)'
    if t=='scheduled_species_values': return {'SS':'60+step(t-1)','SNH':1e-7}
    if t=='number_map': return {'a':1e-12,'b':3.0}
    if t=='units': return {'Q':'m3/h','SNH':'mg/L'}
    if t in('port_map',): return {'x1':1.5,'x2':'?' and 2.5}
    if t=='scheduled_port_map': return {'x1':'10+clip(t, 0, 1)','x2':2.5}
    if t=='port_signals': return {'x3':'sig'}
    if t=='species_values': return {'SS':1.0,'SO':2e-9}
    if t=='string': return 'some, text: a'
    if t=='records': return [{f['name']:val(f,sp) for f in s['fields']} for _ in range(2)]
    if t=='tagged':
        k=list(s['fields'])[-1]; return {'kind':k,**{f['name']:val(f,sp) for f in s['fields'][k]}}
    if t=='reagent': return {'model':'asm1','label':'L','composition':{'SS':4e5}}
    if t=='unsupported': return {'py':1}
    print('TYPE?',t,s['name']); return 'zz'
for k in c.kinds:
    try:
        d=Flowsheet(c); st={s['name']:val(s,None) for s in c.settings(k)}
        d.units['u']=Unit(k,copy.deepcopy(st))
        rows=forms.rows_for(d,'u',mi)
        lab,back=forms.read_rows(d,'u',json.loads(json.dumps(rows)))
        for n in st:
            if back.get(n)!=st[n]: print(k,n,'\n    in ',st[n],'\n    out',back.get(n))
        # unset: defaults shown vs in use
        d.units['u']=Unit(k,{'model':'asm1'} if 'model' in st else {})
        rows=forms.rows_for(d,'u',mi); _,b2=forms.read_rows(d,'u',rows)
        ex={n:v for n,v in b2.items() if n!='model' and v is not None}
        if ex: print(k,'BLANK unit reads back as',ex)
        for m in ('asm2d','asm3'):
            if 'model' in st:
                d.units['u']=Unit(k,{'model':m}); rows=forms.rows_for(d,'u',mi); _,b2=forms.read_rows(d,'u',rows)
                ex={n:v for n,v in b2.items() if n!='model' and v is not None}
                if ex: print(k,m,'BLANK unit reads back as',ex)
    except Exception: print(k); traceback.print_exc(limit=3)
