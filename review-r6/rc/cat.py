from tests.ui.inprocess import InProcessWorker
c=InProcessWorker().request('catalog')
ks=c['kinds'] if isinstance(c,dict) else c
ks=ks.values() if isinstance(ks,dict) else ks
for k in ks:
    for s in k['settings']:
        if s['type']=='tagged':
            for t,fs in s['fields'].items():
                print(k['kind'],s['name'],t,[(f['name'],f['type'],f['default']) for f in fs if f['type'] not in('number','integer')])
        elif s['type']=='boolean': print(k['kind'],s['name'],'boolean',s['default'],s['optional'] if 'optional' in s else '')
        elif s['type']=='records': print(k['kind'],s['name'],'rec',[(f['name'],f['default'],f['optional']) for f in s['fields'] if f['type']=='boolean'])
        elif s['type']=='unsupported': print(k['kind'],s['name'],'unsupported',s['required'])
