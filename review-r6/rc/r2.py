from h import *
import yaml, traceback, time, aquakin, numpy as np
def T(f):
    print('=====',f.__name__)
    try: f()
    except Exception: traceback.print_exc(limit=5)
def proj(t,n):
    d=W/n; shutil.rmtree(d,ignore_errors=True); shutil.copytree(C/'tpl'/t,d); return d
def i5():
    d=proj('sbr','i5'); f=d/'flowsheet.yaml'; y=yaml.safe_load(f.read_text())
    for extra in ({},{'stripped':{'SNO':1.0}},{'air':{'depth':4.0,'sote':0.2}}):
        z=json.loads(json.dumps(y)); z['units']['tank']['aeration'].update(extra); f.write_text(yaml.safe_dump(z))
        e=ed(f); print(extra,'opened',list(e.doc.units)); 
        if not e.doc.units: print(e.state.message); continue
        sel(e,'tank'); print(' before',e.doc.units['tank'].settings['aeration'],'| shown',{k:v for k,v in show(e).items() if k.startswith('aeration')})
        print(' ok before',e._check_unit('tank')); e.apply_form(rows(e)); print(' after apply unchanged',e.doc.units['tank'].settings['aeration'],'unsaved',e._unsaved(),'check',e._check_unit('tank'),'msg',e.state.message)
        # retyping True / true
    e=ed(proj('sbr','i5b')/'flowsheet.yaml'); sel(e,'tank')
    for v in ('True','true','yes','TRUE'):
        e.apply_form(setr(e,aeration__temperature_correction=v)); print(repr(v),'->',e.doc.units['tank'].settings['aeration'].get('temperature_correction'), e.state.sel_errors)
def i4():
    d=project('bsm1','i4'); f=d/'flowsheet.yaml'; e=ed(f); n=lambda:len(yaml.safe_load(f.read_text())['models'].get('asm1',{}).get('parameters') or {})
    def sw(a,b):
        sel(e,'tank1'); r=rows(e); i=[k for k,x in enumerate(r) if x['key']=='model'][0]; e.reshape_form(r,i,b); e.use_model(a,b)
    print('start',n()); sw('asm1','asm3'); m1=e.state.message; sw('asm3','asm1'); e.save(); print('no save between:',n(),e.state.message)
    sw('asm1','asm3'); e.save(); print('save asm3',list(yaml.safe_load(f.read_text())['models']),e.state.message); print('can_undo',e.state.can_undo)
    print('warnings/errors',e._check_plant())
    sw('asm3','asm1'); e.save(); print('back',n(),e.state.message); 
    # undo route
    for _ in range(4): e.undo()
    print('after 4 undos',list(e.doc.meta['models']),len(e.doc.model_parameters('asm1')))
def i6():
    d=proj('tank','i6'); f=d/'flowsheet.yaml'; e=ed(f); e.refresh_studies(); e.new_study(); e.set_study_kind('scenarios',{}); dr=json.loads(json.dumps(e.state.study_draft))
    R=lambda n,v:{'name':n,'values':[{'name':a,'value':b} for a,b in v],'influents':[]}
    dr['scenarios']=[R('low',[('asm1.muH','3')]),R('low',[('asm1.muH','8')]),R('typo',[('','9')])]
    if 'observables' in dr: dr['observables']=[{'stream':'','channels':['SNH'],'measures':{}}]
    e.save_study_dialog('sc','scenarios',dr); print(repr(e.state.message),repr(e.state.study_error)); print((d/'studies/sc/study.yaml').read_text()); print([(s['name'],s['state'],s['reasons'],s['notes'],s['warned']) for s in e.state.studies])
    e.new_study(); e.set_study_kind('simulate',{}); dr=json.loads(json.dumps(e.state.study_draft)); dr['parameters']=[{'name':'asm1.muH','value':'3'},{'name':'asm1.muH','value':'8'},{'name':'','value':'9'}]; dr['observables']=[{'stream':'','channels':['SNH'],'measures':{}}]
    e.save_study_dialog('sim','simulate',dr); print(repr(e.state.message),repr(e.state.study_error)); print((d/'studies/sim/study.yaml').read_text())
    # thousands separator
    from aquakin_ui.study_form import _numbers
    for t in ('1,234.5','1,234','1,234,567','1,234.5, 2'): 
        try: print(t,_numbers('x',t))
        except ValueError as x: print(t,'refused',x)
    form=e._study_form
    base=lambda: json.loads(json.dumps(dr0))
    e.new_study(); e.set_study_kind('simulate',{}); dr0=json.loads(json.dumps(e.state.study_draft)); print('time draft',dr0['time'])
    for lst in ('1,234.5','1,000.5, 1,500.5'):
        dr=base(); dr['time']={**dr0['time'],'dynamic':True,'start':'0','stop':'2000','every':{'mode':'list','start':'','stop':'','num':'','list':lst}}
        e.state.study_error=''; e.save_study_dialog('t'+str(len(lst)),'simulate',dr); print(lst,repr(e.state.message),repr(e.state.study_error)); p=d/f'studies/t{len(lst)}/study.yaml'; print(p.read_text() if p.exists() else 'not written')
    e.set_study_kind('scenarios',{}); dr=json.loads(json.dumps(e.state.study_draft)); print('sweep draft',dr['sweep']); dr['sweep']=[{'name':'tank.kla','mode':'list','list':'1,234.5','start':'','stop':'','num':''}]
    e.state.study_error=''; e.save_study_dialog('sw','scenarios',dr); print('sweep',repr(e.state.message),repr(e.state.study_error)); p=d/'studies/sw/study.yaml'; print(p.read_text() if p.exists() else 'no')
def i9():
    d=proj('tank','i9'); f=d/'flowsheet.yaml'; e=ed(f); e.on_dropped({'kind':'activated_sludge_tank','position':{'x':0,'y':0}}); u=e.state.selected
    e.on_remove({'nodes':['tank'],'edges':[]}); e.on_connect({'source':'feed','sourceHandle':'out','target':u,'targetHandle':'in'})
    print('settings',e.doc.units[u].settings,'| shown',show(e).get('zones'),'| unit check',e._check_unit(u)); print('plant check',e._check_plant())
    print([ (s['name'],s['required'],s['default']) for s in e.catalog.settings('activated_sludge_tank')])
    e.save(); print('Save msg',e.state.message); print(yaml.safe_load(f.read_text())['units'][u]['zones'])
    print('after save: errors',e._check_unit(u),e._check_plant().get('error')); sel(e,u); print('form now',show(e)['zones'])
    # which other kinds are the same: required setting left unset but Save writes a placeholder
    for k in e.catalog.kinds:
        req=[s['name'] for s in e.catalog.settings(k) if s['required'] and s['name']!='model']
        d2=proj('tank','i9_'+k); e2=ed(d2/'flowsheet.yaml'); 
        try:
            e2.on_dropped({'kind':k,'position':{'x':0,'y':0}}); u2=e2.state.selected; before=dict(e2.doc.units[u2].settings); c=e2._check_unit(u2); pc=e2._check_plant(); e2.save(); a=yaml.safe_load((d2/'flowsheet.yaml').read_text())['units'].get(u2) or {}
            print(k,'| check',(c or 'ok')[:70],'| plant',pc.get('ok'),(pc.get('error') or '')[:70],'| save',(e2.state.message or '')[-90:],'| filled',{n:a.get(n) for n in req if n not in before})
        except Exception as x: print(k,'EXC',repr(x)[:150])
def i9b():
    for k in ('splitter','setpoint_splitter','mixer'):
        d=proj('tank','i9b_'+k); f=d/'flowsheet.yaml'; e=ed(f); e.on_dropped({'kind':k,'position':{'x':0,'y':0}}); u=e.state.selected; print(k,'before',e.doc.units[u].settings,'ports',e.doc.ports(u),'shown',show(e)); e.publish()
        print('  plant',e._check_plant().get('error')); e.save(); print('  after',e.doc.units[u].settings)
def i4b():
    d=project('bsm1','i4b'); f=d/'flowsheet.yaml'; e=ed(f)
    def sw(a,b):
        sel(e,'tank1'); r=rows(e); i=[k for k,x in enumerate(r) if x['key']=='model'][0]; e.reshape_form(r,i,b); e.use_model(a,b)
    P=lambda p,m:{k:float(p.default_parameters()[p.parameter_index(m+'.'+k)]) for k in ('muH','KS','muA')}
    print(P(aquakin.Plant.from_spec(f),'asm1')); sw('asm1','asm1_ammonia_limitation'); print(e.state.message,'plant',{k:e._check_plant().get(k) for k in('ok','error','warnings')}); e.save(); print(e.state.message,yaml.safe_load(f.read_text())['models']); print(P(aquakin.Plant.from_spec(f),'asm1_ammonia_limitation'))
    sw('asm1_ammonia_limitation','asm1'); e.save(); print(e.state.message,'plant',{k:e._check_plant().get(k) for k in('ok','error','warnings')}); print(P(aquakin.Plant.from_spec(f),'asm1'))
for g in (i5,i9b,i4b): T(g)
