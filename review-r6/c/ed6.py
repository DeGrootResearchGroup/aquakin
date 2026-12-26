from h import *
import yaml, traceback, time
exec(open('ed4.py').read().split('def newparam')[0].split('import yaml, traceback, time')[1])
def aertank():
    d=tank('at'); e=ed(d/'flowsheet.yaml'); e.on_dropped({'kind':'activated_sludge_tank','position':{'x':0,'y':0}}); u=e.state.selected
    print('settings',e.doc.units[u].settings,'unit check',e._check_unit(u)); print('zones row',[r for r in rows(e) if r['key']=='zones'][0]['value'])
    e.on_remove({'nodes':['tank'],'edges':[]}); e.on_connect({'source':'feed','sourceHandle':'out','target':u,'targetHandle':'in'}); print(e._check_plant()); e.save(); print(e.state.message, yaml.safe_load((d/'flowsheet.yaml').read_text())['units'].get(u))
def dropped_defaults():
    d=tank('dd'); e=ed(d/'flowsheet.yaml')
    for k in e.catalog.kinds:
        e.on_dropped({'kind':k,'position':{'x':0,'y':0}}); u=e.state.selected; df=e.catalog.defaults(k)
        print(k,'|',e._check_unit(u),'|',{s['name']:(s['default'],[ (r['value'],r['placeholder']) for r in rows(e) if r['key']==s['name']]) for s in e.catalog.settings(k) if s['default'] not in(None,{},[],'',False) and s['type'] not in ('number','integer','port_name','boolean','choice') and s['name'] not in e.doc.units[u].settings})
def modes():
    d=project('bsm2'); e=ed(d/'flowsheet.yaml')
    for u,x in e.doc.units.items():
        if x.kind in('dosing','sbr','storage'): sel(e,u); print(u,x.kind,{k:v for k,v in show(e).items() if v not in('',[],None)})
for f in (aertank,dropped_defaults,modes): T(f)
