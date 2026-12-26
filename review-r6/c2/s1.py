from h import *
from aquakin.study import common
from aquakin_ui.study_form import *
wk=InProcessWorker(); form=wk.request('study_form')
def fields():
    for k in form['kinds']:
        F=set(k['fields'])|set(k['required']); A=set(common.KIND_FIELDS[k['kind']]) if k['kind'] in common.KIND_FIELDS else set(); print(k['kind'],'in study file but not in the form:',sorted(A-F))
def concurrent():
    d=tank('sc1'); p=d/'studies/a'; p.mkdir(parents=True); y=p/'study.yaml'; st={'kind':'simulate','streams':['effluent'],'parameters':{'asm1.muA':0.8}}; y.write_text(yaml.safe_dump({'study':st}))
    e=ed(d/'flowsheet.yaml'); e.refresh_studies(); e.edit_study('a'); print(e.state.study_dialog_open,e.state.study_draft['parameters']); draft=json.loads(json.dumps(e.state.study_draft))
    y.write_text(yaml.safe_dump({'study':{**st,'parameters':{'asm1.muA':0.4},'streams':['effluent','feed']}})); e.follow_disk(); print('dialog still',e.state.study_dialog_open,e.state.study_draft['parameters'],e.state.study_error)
    e.save_study_dialog('a','simulate',draft); print('msg',e.state.message,'err',e.state.study_error); print(y.read_text())
def desc():
    d=project('bsm1','sd'); e=ed(d/'flowsheet.yaml'); e.refresh_studies()
    for n in ('steady','dry_weather'):
        y=d/f'studies/{n}/study.yaml'; a=yaml.safe_load(y.read_text())['study']; e.edit_study(n); e.save_study_dialog(n,e.state.study_kind,json.loads(json.dumps(e.state.study_draft))); b=yaml.safe_load(y.read_text())['study']; print(n,e.state.study_error,{k:(a.get(k),b.get(k)) for k in set(a)|set(b) if a.get(k)!=b.get(k)})
def two():
    d=tank('tw'); f=d/'flowsheet.yaml'; e1,e2=ed(f),ed(f); ap(e1,'tank',volume='1000'); ap(e2,'tank',volume='2000'); e1.save(); print('1',e1.state.message[-40:]); e2.save(); print('2',e2.state.message[-120:]); e2.follow_disk(); print('asked',e2.state.unsaved_open,e2.state.unsaved_text); e2.answer_unsaved('cancel'); e2.simulate(); print('simulate',e2.state.message[-160:])
    # model tab in window 2 while window 1 changed the flowsheet
    e2.open_model('asm1'); dr=json.loads(json.dumps(e2._model.draft)); [p.__setitem__('value','0.5') for p in dr['parameters'] if p['name']=='muA']; e2.apply_model(dr); print('model',e2.state.message[-160:])
    # window 1 renames a model file edit; window 2 clean
    e3=ed(f); e1.open_model('asm1'); dr=json.loads(json.dumps(e1._model.draft)); [p.__setitem__('value','0.5') for p in dr['parameters'] if p['name']=='muA']; e1.apply_model(dr); e1.answer_model_dialog('save','mine'); print(e1.state.message[-60:]); e3.follow_disk(); print('win3',e3.state.message,e3.doc.units['tank'].settings['model'])
    e3.open_model('mine'); e1.open_model('mine'); dr=json.loads(json.dumps(e1._model.draft)); [p.__setitem__('value','0.6') for p in dr['parameters'] if p['name']=='muA']; e1.apply_model(dr); print(e1.state.message[-60:]); e3.follow_disk(); print('win3 model tab shows',[p['value'] for p in e3._model.draft['parameters'] if p['name']=='muA'],'state',[p['value'] for p in e3.state.model_draft['parameters'] if p['name']=='muA'],e3.state.message[-60:])
for f in (fields,concurrent,desc,two): T(f)
