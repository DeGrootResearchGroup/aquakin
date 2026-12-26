from h import *
import yaml, traceback, time
exec(open('ed4.py').read().split('def newparam')[0].split('import yaml, traceback, time')[1])
def portname():
    d=tank('pn'); e=ed(d/'flowsheet.yaml'); sel(e,'tank'); print(e.doc.meta['streams']); e.state.message=''
    e.apply_form(setr(e,output_port='effl')); print(e.doc.meta['streams'],repr(e.state.message),e.state.confirm_open, e._check_plant()['warnings'])
def hourly():
    d=tank('hr'); f=d/'flowsheet.yaml'; s=f.read_text().replace('time_unit: d','time_unit: h'); f.write_text(s); e=ed(f); sel(e,'feed'); print([(r['key'],r['suffix']) for r in rows(e) if r['suffix']]); sel(e,'tank'); print([(r['key'],r['suffix'],r['placeholder']) for r in rows(e)][:9]); print([(r['key'],r['value'],r['placeholder'],r['suffix']) for r in e.state.plant_rows])
def units_infl():
    d=tank('ui'); e=ed(d/'flowsheet.yaml'); sel(e,'feed')
    for v in ['Q: m3/h','Q: m3/h, T: degC','Q=m3/h','SNH: mg/L','SNH: mmol/L','Q: gpm','SNHH: mg/L','q: m3/h','T: C']:
        e.apply_form(setr(e,units=v)); print(repr(v),e.doc.units['feed'].settings.get('units'),e.state.sel_errors,e._check_unit('feed'),[r['suffix'] for r in rows(e) if r['key'] in('Q','T')])
    e.apply_form(setr(e,units='')); 
    for v in ['20','293.15','20 + 5*sin(2*pi*t)']: e.apply_form(setr(e,T=v)); print('T',v,e._check_unit('feed'),e._check_plant().get('warnings'),e._check_plant().get('error'))
def cond():
    d=tank('cd'); e=ed(d/'flowsheet.yaml'); sel(e,'tank'); print({k:v for k,v in show(e).items() if 'cond' in k})
    for v in ['20','15,5','','288.15']: e.apply_form(setr(e,conditions__T=v)); print(repr(v),e.doc.units['tank'].settings.get('conditions'),e.state.sel_errors,e._check_unit('tank'),e._check_plant().get('error'),e._check_plant().get('warnings'))
def aertank():
    d=tank('at'); e=ed(d/'flowsheet.yaml'); e.on_dropped({'kind':'activated_sludge_tank','position':{'x':0,'y':0}}); u=e.state.selected; print(show(e)); 
    r=rows(e); [x for x in r if x['key']=='zones'][0]['value'][1]['volume']='2500'; [x for x in r if x['key']=='zones'][0]['value'].append({'name':'anox','volume':'5'}); e.apply_form(r); print(e.doc.units[u].settings['zones'],e.state.sel_errors,e._check_unit(u))
def noedit_apply():
    for n in ('bsm1','bsm2'):
        d=project(n); e=ed(d/'flowsheet.yaml'); a=e.doc.to_spec()
        for u in list(e.doc.units):
            sel(e,u); e.apply_form(rows(e)); 
        b=e.doc.to_spec(); 
        for u in a['units']:
            for k in set(a['units'][u])|set(b['units'][u]):
                x,y=a['units'][u].get(k),b['units'][u].get(k)
                if x!=y and not (x in (None,{},[]) and y is None): print(n,u,k,x,'->',y)
        print(n,{k for k in a if a[k]!=b[k]})
        fp=lambda s:e.worker.request('fingerprint',spec=s,base_dir=str(d))
        try: print('fp equal',fp(a)==fp(b))
        except Exception as x: print(x)
for f in (portname,hourly,units_infl,cond,aertank,noedit_apply): T(f)
