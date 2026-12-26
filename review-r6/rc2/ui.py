import json,shutil,yaml,sys,traceback,warnings,numpy as np
from pathlib import Path
from trame.app import get_server
from aquakin_ui.app import Editor
from aquakin_ui.settings import Settings
from tests.ui.inprocess import InProcessWorker,InProcessRun
W=Path('/tmp/claude-0/s/454775769116/scratchpad/rc2/work'); W.mkdir(exist_ok=True); wk=InProcessWorker(); k=[0]
def proj(n):
    d=W/n; shutil.rmtree(d,ignore_errors=True); shutil.copytree('/tmp/claude-0/s/454775769116/scratchpad/c/tpl/tank',d); return d
def ed(f=None):
    k[0]+=1; return Editor(get_server(name=f'r{k[0]}',client_type='vue3'),worker=wk,path=f,settings=Settings(),start_run=InProcessRun)
def rows(e): return json.loads(json.dumps(e.state.sel_rows))
def sel(e,u): e.on_select({'nodes':[u],'edges':[]})
def put(e,u,**kv):
    sel(e,u); r=rows(e)
    for a,b in kv.items(): next(x for x in r if x['key']==a.replace('__','.'))['value']=b
    e.apply_form(r); return e.state.sel_errors
def model(e,name,par,val,save=None):
    e.open_model(name); d=json.loads(json.dumps(e._model.draft)); next(p for p in d['parameters'] if p['name']==par)['value']=val; e.apply_model(d)
    dlg={x:e.state[x] for x in ('model_dialog_open','model_dialog_units','model_dialog_warning','model_dialog_references','model_dialog_error')}
    if save: e.answer_model_dialog('save',save)
    return dlg
def chk(e): p=e._check_plant(); return p.get('error'),p.get('warnings')
def i1():
    d=proj('i1'); f=d/'flowsheet.yaml'; s=yaml.safe_load(f.read_text()); s['models']={'asm2d':{'source':'shipped'}}; s['units']['feed']={'kind':'influent','model':'asm2d','Q':1000.,'composition':{'SF':50.}}; s['units']['tank'].update(model='asm2d',aeration={'kla':100.,'species':'SO2'},conditions={'T':293.15}); f.write_text(yaml.safe_dump(s))
    e=ed(f)
    for kind in ('clarifier','thickener','primary_clarifier','ideal_clarifier','mbr','ifas'):
        try:
            e.on_dropped({'kind':kind,'position':{'x':0,'y':0}}); u=e.state.selected; print(kind,e.doc.units[u].settings,'| unit check',str(e._check_unit(u))[:260])
            for x in rows(e):
                if 'tss' in x['key'] or 'particulate' in x['key'] or 'settling' in x['key']: print('    row',{q:x.get(q) for q in ('key','label','value','placeholder','advanced','group','editable','readonly','hint')})
        except Exception as x: print(kind,type(x).__name__,str(x)[:120])
def i2():
    import aquakin
    d=proj('i2'); f=d/'flowsheet.yaml'; e=ed(f); print(put(e,'tank',conditions__T='283.15')); print(chk(e)); sel(e,'tank'); print([ (x['value'],x['hint'],x.get('placeholder')) for x in rows(e) if x['key']=='conditions.T']); e.save()
    for lab,t in (('tank 10C feed 20C',293.15),('both 10',283.15)):
        s=yaml.safe_load(f.read_text()); s['units']['feed']['T']=t
        p=aquakin.Plant.from_spec(s); r=p.solve((0.,20.),t_eval=np.array([20.])); print(lab,'SNH',float(r.C_named('tank','SNH')[-1]))
    sel(e,'feed'); print('feed T row',[(x['value'],x['hint']) for x in rows(e) if x['key']=='T'])
def i3():
    d=proj('i3'); e=ed(d/'flowsheet.yaml'); print('undo available',e.state.can_undo); print(model(e,'asm1','muA','0.5','mine')); u=lambda:(e.doc.units['tank'].settings['model'],e.doc.units['tank'].settings['volume'])
    print('A no earlier edit: can_undo',e.state.can_undo,u())
    d=proj('i3b'); e=ed(d/'flowsheet.yaml'); put(e,'tank',volume='2500'); e.save(); model(e,'asm1','muA','0.5','mine'); print('B after',u(),e.state.can_undo); e.undo(); print('  one undo:',u(),'message',repr(e.state.message),'dirty',e.state.dirty,'model tab',e._model.document and e._model.document['name'],'file',(d/'models').exists(),yaml.safe_load((d/'flowsheet.yaml').read_text())['units']['tank']['model'])
    d=proj('i3c'); e=ed(d/'flowsheet.yaml'); e.on_move([{'id':'tank','position':{'x':9,'y':9}}]); model(e,'asm1','muA','0.5','mine'); e.undo(); print('C moved a box only:',u(),repr(e.state.message))
def i4():
    d=proj('i4'); p=d/'studies/a'; p.mkdir(parents=True); y=p/'study.yaml'; y.write_text(yaml.safe_dump({'study':{'kind':'simulate','streams':['effluent'],'parameters':{'asm1.muA':.8}}})); e=ed(d/'flowsheet.yaml'); e.refresh_studies(); e.edit_study('a'); dr=json.loads(json.dumps(e.state.study_draft)); y.write_text(y.read_text().replace('0.8','0.4')); e.follow_disk(); print('open',e.state.study_dialog_open,'err',repr(e.state.study_error),'msg',repr(e.state.message)); e.save_study_dialog('a','simulate',dr); print('after save',e.state.message,yaml.safe_load(y.read_text()))
def i5():
    d=proj('i5'); (d/'models').mkdir(); mf=d/'models/mine.yaml'; b='model: {name: mine, extends: asm1}\nparameters:\n  muH: {value: 6.0}\n'; mf.write_text(b); f=d/'flowsheet.yaml'; f.write_text(f.read_text().replace('asm1: {source: shipped}','mine: {source: models/mine.yaml}').replace('model: asm1','model: mine')); e=ed(f); sel(e,'tank'); print('start',chk(e)[0])
    mf.write_text(b+'conditions:\n  - {name: inhib, default: 1.0}\nreactions:\n  - {name: aerobic_growth_autotrophs, rate: "{inhib} * rho_auto_aerobic"}\n'); f.write_text(f.read_text().replace('conditions: {T: 293.15}','conditions: {T: 293.15, inhib: 0.2}'))
    e.follow_disk(); e.open(f); sel(e,'tank'); print('after Open rows',[x['key'] for x in rows(e) if x['key'].startswith('cond')],'doc',e.doc.units['tank'].settings['conditions'],chk(e)[0]); print(put(e,'tank',volume='3100')); print('after Apply',e.doc.units['tank'].settings['conditions'],e.state.message,chk(e)[0]); e.save(); print('file',yaml.safe_load(f.read_text())['units']['tank']['conditions'])
    e.open_model('mine'); print('Model tab conditions',e._model.document.get('conditions'))
    mf.write_text(b.replace('6.0','oops')); e.follow_disk(); print('broken, same flowsheet: checks',chk(e)[0]); put(e,'tank',volume='3200'); print('  after an edit:',str(chk(e)[0])[:200],str(e._check_unit('tank'))[:200]); e2=ed(f); print('fresh editor',str(chk(e2)[0])[:200])
def i6():
    d=proj('i6'); e=ed(d/'flowsheet.yaml'); e.on_dropped({'kind':'setpoint_splitter','position':{'x':0,'y':0}}) ; u=e.state.selected; print(e.doc.units[u].settings,[(x['key'],x.get('type')) for x in rows(e)]); key='output_port_flows'; print(put(e,u,**{key:'ras: 200, ras: 300'})); print(e.doc.units[u].settings,repr(e.state.message),e._check_unit(u)); r=rows(e); print(put(e,'tank',constants=None) if 0 else [(x['key'],x.get('hint')[:80],type(x['value']).__name__) for x in r if x['key'] in('constants','output_port_flows')])
    put(e,u,constants=[{'name':'a','value':'1'},{'name':'a','value':'2'}]); print('constants rows twice',e.doc.units[u].settings,e.state.sel_errors)
    e.on_dropped({'kind':'clarifier','position':{'x':0,'y':0}}); u=e.state.selected; x=[q for q in rows(e) if q['key'] in('tss_factors','settling_params')]; print(put(e,u,area='1500',height='4',underflow_Q='100',settling_params=[{'name':'v0','value':'400'},{'name':'v0','value':'500'}]),e.doc.units[u].settings.get('settling_params'))
def i7():
    import aquakin
    for lab,sig,law in (('ok','kla1','clip(50,0,240)'),('missing','klaZ','clip(50,0,240)')):
        d=proj('i7'+lab); f=d/'flowsheet.yaml'; e=ed(f); e.on_dropped({'kind':'expression_controller','position':{'x':0,'y':0}}); x=e.state.selected; print(put(e,x,signal_name=sig,law=law,model='')); sel(e,'tank'); r=rows(e); e.reshape_form(r,[j for j,q in enumerate(r) if q['key']=='aeration.mode'][0],'kla_signal'); print(put(e,'tank',aeration__value='kla1')); print(lab,'checks',chk(e)); e.save()
        p=aquakin.Plant.from_spec(f); print('  python check()',p.check().ok,p.check().summary()[-300:])
        try: p.solve((0.,1.),t_eval=np.array([1.])); print('  ran')
        except Exception as q: print('  run:',type(q).__name__,str(q)[:250])
def i8():
    from aquakin.study import run_study
    d=proj('i8'); p=d/'studies/a'; p.mkdir(parents=True); (p/'study.yaml').write_text(yaml.safe_dump({'study':{'kind':'simulate','streams':['effluent'],'parameters':{'asm1.muA':.5}}})); e=ed(d/'flowsheet.yaml'); print(model(e,'asm1','bA','0.06','asm1_x')); print(e.state.message); e.refresh_studies(); print([(s['name'],s['state'],s['reasons']) for s in e.state.studies])
    try: print(run_study(p).state)
    except Exception as x: print(type(x).__name__,str(x)[:300])
def i5b():
    d=proj('i5b'); (d/'models').mkdir(); mf=d/'models/mine.yaml'; b='model: {name: mine, extends: asm1}\nparameters:\n  muH: {value: 6.0}\n'; mf.write_text(b); f=d/'flowsheet.yaml'; f.write_text(f.read_text().replace('asm1: {source: shipped}','mine: {source: models/mine.yaml}').replace('model: asm1','model: mine')); e=ed(f); e.simulate if 0 else None
    print('ok',chk(e)[0],e._check_unit('tank')); mf.write_text(b.replace('6.0','oops')); e.follow_disk(); print('broken: checks',chk(e)[0],e._check_unit('tank')); sel(e,'tank'); print(' select',chk(e)[0]); put(e,'tank',volume='3200'); print(' after edit',str(chk(e)[0])[:90]); e.open(f); print(' after open',str(chk(e)[0])[:90])
def i3d():
    d=proj('i3d'); e=ed(d/'flowsheet.yaml'); put(e,'tank',volume='2500'); model(e,'asm1','muA','0.5','mine'); e.undo(); print('nodes',[ (n['id'],{q:v for q,v in n.items() if q not in('position','ports')}) for n in e.state.nodes][:2]); print('models entry',e.doc.model_files(),'to_spec models',e.doc.to_spec()['models'],'choices',e.state.model_names,'dirty',e.state['dirty']); print(chk(e)[0]); e.simulate(); print('simulate',e.state.message, yaml.safe_load((d/'flowsheet.yaml').read_text())['units']['tank'])
for n in sys.argv[1:]:
    print('=====',n,flush=True)
    try: globals()[n]()
    except Exception: traceback.print_exc(limit=5)
