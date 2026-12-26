from h import *
import yaml, traceback
exec(open('ed2.py').read().split("def rename_stream_used")[0].split("import yaml, traceback")[1].replace('high load','high'))
def newsolid():
    d=project('bsm1'); e=ed(d/'flowsheet.yaml'); print(e.doc.units['clarifier'].kind,e.doc.units['clarifier'].settings['particulate_species'])
    e.open_model('asm1'); m=e._model
    e.add_model_species(m.draft,'XMIC'); print(e.state.model_species_error, m.draft['species'][-1])
    dr=m.draft; k=[r for r in dr['reactions'] if r['name']=='decay_heterotrophs'][0]
    for x in k['stoichiometry']:
        if x['species']=='XMIC': x['value']='0.1'
        if x['species']=='XS': print('XS coef',x['value'])
    for x in k['stoichiometry']:
        if x['species']=='XS': x['value']='('+x['value']+') - 0.1' 
    dr['species'][-1]['composition']={'COD':'1.0','N':'0.08'} if dr['species'][-1].get('composition') is not None else None
    e.apply_model(dr); print('msg',e.state.message, e.state.model_errors, e.state.model_general); print('dialog',e.state.model_dialog_open,e.state.model_dialog_error,e.state.model_dialog_warning,e.state.model_dialog_references,e.state.model_new_name)
    e.answer_model_dialog('save','asm1_mic'); print(e.state.message); print(e.doc.units['clarifier'].settings['particulate_species'])
    print([e._check_unit(u) for u in e.doc.units], e._check_plant()); sel(e,'clarifier'); print('form',show(e)['particulate_species']); print(d)
def anammox():
    d=project('bsm1'); e=ed(d/'flowsheet.yaml')
    c=e._check_plant
for f in (dialog_dups,newsolid): T(f)
