from h import *
from aquakin_ui import model_form as mf_
import aquakin, numpy as np
import u2; 
from u2 import mk,S,cell,FS
def names():
    d=project('bsm1','nm'); shutil.rmtree(d/'studies'); (d/'models').mkdir(); (d/'models/mine.yaml').write_text('model: {name: mine, extends: asm1}\nparameters: {muH: {value: 9.0}}\n')
    e=ed(d/'flowsheet.yaml'); e.open_model('asm1'); dr=json.loads(json.dumps(e._model.draft)); [p for p in dr['parameters'] if p['name']=='muA'][0]['value']='0.2'
    e.apply_model(dr); print('offered',e.state.model_new_name)
    for n in ('mine','asm1','ASM1','asm2d','a b','../x',''): e.plan_model_name(n); print(repr(n),'|',e.state.model_dialog_error,'|',e.state.model_dialog_units[:2]); 
    e.answer_model_dialog('save','mine'); print('msg',e.state.message, e.state.model_dialog_error); print((d/'models/mine.yaml').read_text())
def shared():
    d=mk('shared'); (d/'flowsheet_b.yaml').write_text(FS.replace('name: p','name: b').replace('Y: 0.5}','Y: 0.45}'))
    e=ed(d/'flowsheet_b.yaml'); e.save(); print(e.state.message); 
    e=ed(d/'flowsheet.yaml'); e.open_model('varm'); dr=json.loads(json.dumps(e._model.draft))
    for p in dr['parameters']:
        if p['name'] in('Y','mu'): p['value']={'Y':'0.65','mu':'7'}[p['name']]
    e.apply_model(dr); print(e.state.message,e.state.model_dialog_open,e.state.model_dialog_warning)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); P=aquakin.Plant.from_spec(d/'flowsheet_b.yaml'); print({k:float(v) for k,v in zip(P.parameter_names(),P.default_parameters()) if 'varm' in k},[str(x.message)[:200] for x in w])
def rename_expr():
    # edit a named rate in the child: 'gro' is a named expression. typed rate
    d=mk('rexp'); e=ed(d/'flowsheet.yaml'); e.open_model('varm'); dr=json.loads(json.dumps(e._model.draft)); print([(r['name'],r['rate']) for r in dr['reactions']], e.state.model_matrix['reactions'][0]['rate'])
    dr=mf_.remove_reaction(dr,0); dr=mf_.add_reaction(dr,[s['name'] for s in dr['species']]); r=dr['reactions'][-1]; r['name']='g2'; r['rate']='gro*0.5'; cell(dr,'g2','X','1'); cell(dr,'g2','S','-2'); cell(dr,'g2','O2','auto'); cell(dr,'g2','NH','auto')
    e.apply_model(dr); print(e.state.message,e.state.model_general,e.state.model_errors); print((d/'models/varm.yaml').read_text()); m=aquakin.load_model_from_file(d/'models/varm.yaml'); print(m.reaction_names,S(m)); C=m.concentrations({}); print(np.asarray(m.rates(C,m.default_parameters(),{'T':np.array([293.15])},0)), 5*100/120*500*.5, .3*500)
    # species with conserved: add species with composition and auto
    e.add_model_species(e._model.draft,'P'); dr=json.loads(json.dumps(e._model.draft)); sp=dr['species'][-1]; print(sp); sp['composition'].update(COD='1.42',N='') ; cell(dr,'decay','P','0.1'); e.apply_model(dr); print(e.state.model_dialog_references,e.state.model_errors,e.state.model_general); e.answer_model_dialog('save'); m=aquakin.load_model_from_file(d/'models/varm.yaml'); print(m.species,S(m), 'hand O2', -(1-.9-.142),'NH',.08-.027)
for f in (names,): T(f)
