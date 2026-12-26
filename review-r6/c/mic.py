"""Add a particulate species in the Model tab, save, and run BSM1: does the clarifier settle it?"""
import sys, warnings; warnings.simplefilter('always')
from h import *
import numpy as np, aquakin, yaml
d=project('bsm1','mic'); e=ed(d/'flowsheet.yaml'); e.open_model('asm1'); e.add_model_species(e._model.draft,'XMIC')
dr=e._model.draft; dr['species'][-1]['composition']={'COD':'1.0','N':'0.08'}
for r in dr['reactions']:
    if r['name']=='decay_heterotrophs':
        for x in r['stoichiometry']:
            if x['species']=='XMIC': x['value']='0.1'
            if x['species']=='XS': x['value']='1 - f_P - 0.1'
            if x['species']=='XND': x['value']='i_XB - f_P * i_XP - 0.1*0.08'; 
e.apply_model(dr); print('dialog: references',e.state.model_dialog_references,'warning',repr(e.state.model_dialog_warning),'errors',e.state.model_errors)
e.answer_model_dialog('save','asm1_mic'); print(e.state.message); print('plant check',e._check_plant()); print('clarifier settles',e.doc.units['clarifier'].settings['particulate_species'])
S=d/'flowsheet.yaml'; s=yaml.safe_load(S.read_text()); s['units']['clarifier']['particulate_species'].append('XMIC')
(d/'fixed.yaml').write_text(yaml.safe_dump(s,sort_keys=False))
for f in ('flowsheet.yaml','fixed.yaml'):
    p=aquakin.Plant.from_spec(d/f); y=p.steady_state(); sol=p.solve((0.,1.),t_eval=np.array([1.]),y0=y.state)
    ef=p.stream(sol,'effluent'); 
    print(f,{k:round(float(ef.C_named(k)[-1]),4) for k in ('XMIC','XP','SNH','SNO')},'tank5 XMIC',round(float(sol.C_named('tank5','XMIC')[-1]),2), 'effluent COD',[round(float(np.asarray(p.stream(sol,'effluent').C_named(k))[-1]),3) for k in ('XS','XI','XB_H')])
