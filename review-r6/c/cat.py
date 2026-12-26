from aquakin.plant.catalog import catalog, shipped_models
from aquakin_ui.catalog import Catalog
from aquakin_ui import forms
c=Catalog(catalog(),shipped_models())
for k,v in c.kinds.items():
    print("##",k,[ (r['side'],r.get('names') or r.get('field')) for r in v['ports']])
    for s in v['settings']:
        def show(s,ind='  '):
            print(ind,s['name'],s['type'],'REQ' if s['required'] else '', 'def=',s['default'],'per_day=',s.get('per_day'),'when=',s.get('when'),'| suffix(h)=',repr(forms.unit_in(s['help'],'h')),'|',s['help'][:230].replace('\n',' '))
        show(s)
        f=s.get('fields')
        if f:
            for x in (f if isinstance(f,list) else [y for z in f.values() for y in z]): show(x,'      ')
