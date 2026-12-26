from h import *
from aquakin_ui import model_form as mf_
import aquakin, numpy as np
def readd():
    d=project('bsm1','readd'); shutil.rmtree(d/'studies'); e=ed(d/'flowsheet.yaml'); e.open_model('asm1')
    dr=mf_.remove_species(e._model.draft,'SALK'); e.apply_model(dr); print(e.state.model_dialog_open,e.state.model_dialog_error); print([r['message'][:100] for r in e.state.model_dialog_references]); e.answer_model_dialog('save','mine'); print(e.state.message)
    e.open_model('mine'); print(e._model.document['species'])
    e.add_model_species(e._model.draft,'SALK'); dr=e._model.draft
    sp=[s for s in dr['species'] if s['name']=='SALK'][0]; print(sp); sp['units']='g_CaCO3/m3'; sp['description']='alkalinity as CaCO3'; sp['composition']={k:'0' for k in sp['composition']}
    for r in dr['reactions']:
        c=[s for s in r['stoichiometry'] if s['species']=='SALK'][0]
        print('  draft shows',r['name'],repr(c['value']))
        if r['name']=='aerobic_growth_autotrophs': c['value']='-(i_XB/14 + 1/(7*Y_A))*50'
    e.apply_model(dr); print('dialog',e.state.model_dialog_open,e.state.model_dialog_error,e.state.model_dialog_warning,e.state.model_dialog_references,e.state.message); e.answer_model_dialog('save'); print(e.state.message)
    print((d/'models/mine.yaml').read_text())
    m=aquakin.load_model_from_file(d/'models/mine.yaml'); S=np.asarray(m.compute_stoich(m.default_parameters()))[:,m.species_index['SALK']]; print(m.units_of('SALK'),dict(zip(m.reaction_names,S)))
    print('panel now',[(r['name'],[c['value'] for c in r['stoichiometry'] if c['species']=='SALK'][0]) for r in e._model.draft['reactions']])
T(readd)
