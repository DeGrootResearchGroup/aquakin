from h import *
def infl():
    d=tank('i1'); e=ed(d/'flowsheet.yaml'); sel(e,'feed'); print(show(e))
    print('Q expr',ap(e,'feed',Q='Q0*(1+A*sin(2*pi*t))',constants=[{'name':'Q0','value':'1000'},{'name':'A','value':'0.3'}]),chk(e))
    setsp(e,SNH='30 + 5*sin(2*pi*t)',SS='0',XS=''); print(e.doc.units['feed'].settings['composition'],chk(e))
    # rename a constant Q0 -> Qm only in constants
    print('unknown const',ap(e,'feed',constants=[{'name':'Qm','value':'1000'},{'name':'A','value':'0.3'}]),chk(e))
    print('unused const',ap(e,'feed',Q='1000',constants=[{'name':'Qm','value':'1000'}]),chk(e))
    e.save(); print(e.state.message[-60:], yaml.safe_load((d/'flowsheet.yaml').read_text())['units']['feed'])
    e.open(d/'flowsheet.yaml'); print(e.doc.units['feed'].settings['constants'],e.doc.units['feed'].settings['composition'])
    for v in ['1e3','1,000','1 000','1000 m3/d','-5','nan','1_000','٣','0x10','+5','1000.','1000*t','max(1000, t)','inf','t<1']:
        r=ap(e,'feed',Q=v); print(repr(v),repr(e.doc.units['feed'].settings.get('Q')),r,e._check_unit('feed'),(chk(e)[0] or '')[:200])
def series():
    d=tank('i2'); (d/'data').mkdir(); f=d/'data/feed.csv'; f.write_text('t,Q,T,SNH,SS\n0,1000,293.15,30,80\n1,2000,293.15,30,80\n'); e=ed(d/'flowsheet.yaml')
    print('both',ap(e,'feed',series='data/feed.csv'),e._check_unit('feed'),chk(e))
    print('only',ap(e,'feed',series='data/feed.csv',Q='',T=''),e._check_unit('feed'),chk(e)); 
    r=rows(e); [x for x in r if x['key']=='composition'][0]['value']=[]
    e.apply_form(r); print('only2',e.doc.units['feed'].settings,e._check_unit('feed'),chk(e)); e.save(); print(e.state.message[-80:])
    f.write_text(f.read_text().replace('30','60')); e.follow_disk(); print('table edited on disk; plant check:',chk(e)); e._plant_check=(None,None); print('  recheck',chk(e))
    r=rows(e); [x for x in r if x['key']=='composition'][0]['value'].append({'species':'SNH','value':'5'}); e.apply_form(r); print('series+comp',e.doc.units['feed'].settings.get('composition'),e._check_unit('feed'),chk(e))
def lab():
    d=tank('i3'); e=ed(d/'flowsheet.yaml')
    r=setr(e,lab=[{'name':'total_cod','value':'400'},{'name':'tkn','value':'40'}]) if False else None
    sel(e,'feed'); print('lab+comp',ap(e,'feed',lab=[{'name':'total_cod','value':'400'},{'name':'tkn','value':'40'}]),e._check_unit('feed'),chk(e))
    r=rows(e); [x for x in r if x['key']=='composition'][0]['value']=[]
    e.apply_form(r); print('lab',e.doc.units['feed'].settings,e._check_unit('feed'),chk(e))
    print('units w/ lab',ap(e,'feed',units='Q: m3/h'),e._check_unit('feed'),chk(e))
    print('Q expr lab',ap(e,'feed',units='',Q='1000+100*sin(2*pi*t)'),e._check_unit('feed'),chk(e))
    print('fractions wo lab',ap(e,'feed',lab=[],fractions=[{'name':'f_xu','value':'0.13'}]),e._check_unit('feed'),chk(e))
    e.save(); print(e.state.message)
def model_switch():
    d=tank('i4'); e=ed(d/'flowsheet.yaml'); 
    for m in ('asm3','asm2d','adm1','asm1'):
        sel(e,'feed'); r=rows(e); i=[j for j,x in enumerate(r) if x['key']=='model'][0]; e.reshape_form(r,i,m); s=e.doc.units['feed'].settings; print(m,s.get('composition'),e._check_unit('feed'))
        t=[x for x in rows(e) if x['key']=='composition'][0]; print('   units shown',{k:t['units'].get(k) for k in s['composition']},'others',[ (r['key'],r['others']) for r in rows(e) if r.get('others')])
def units():
    d=tank('i5'); e=ed(d/'flowsheet.yaml')
    print(ap(e,'feed',units='Q: m3/h, t: h'),[(r['key'],r['suffix']) for r in rows(e) if r['key'] in('Q','T')],chk(e))
    print(ap(e,'feed',units='',time_unit='h'),[(r['key'],r['suffix']) for r in rows(e) if r['key'] in('Q','T')],chk(e))
    p=e.worker; import aquakin; e.save(); P=aquakin.Plant.from_spec(d/'flowsheet.yaml'); s=P.influents['feed']; print(type(s).__name__,getattr(s,'Q',None))
    for u in ('mgd','MGD','L/s','gpm','ML/d','m3/s','m³/h'): print(u,ap(e,'feed',time_unit='',units=f'Q: {u}'),[(r['suffix']) for r in rows(e) if r['key']=='Q'],e._check_unit('feed'))
    for u in ('SNH: mmol/L','SNH: g_N/m3','SNH: kg/m3','SALK: mg/L','SS: g/L','SALK: mg_CaCO3/L'): print(u,ap(e,'feed',units=u),e._check_unit('feed'))
for f in (infl,series,lab,model_switch,units): T(f)
