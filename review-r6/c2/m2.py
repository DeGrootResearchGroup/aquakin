from h import *
import aquakin, numpy as np
from aquakin_ui import model_form as mf_
exec(open('m1.py').read().split('def edit_all')[0].split('import aquakin, numpy as np, jax.numpy as jnp')[1])
def undo_model():
    d=tank('u1'); e=ed(d/'flowsheet.yaml'); ap(e,'tank',volume='2500'); e.open_model('asm1'); dr=newdraft(e); par(dr,'muA')['value']='0.5'; e.apply_model(dr); e.answer_model_dialog('save','asm1_a'); print(e.state.message)
    ap(e,'feed',T='288.15'); e.undo(); print('undo 1:',e.doc.units['tank'].settings['volume'],e.doc.units['tank'].settings['model'],e.doc.units['feed'].settings['T']); e.undo(); print('undo 2 (the volume edit made before the model was saved):',e.doc.units['tank'].settings['volume'],e.doc.units['tank'].settings['model'],'msg',repr(e.state.message),'can undo',e.state.can_undo); print(chk(e)[0])
def stale():
    d=tank('u2'); (d/'models').mkdir(); mf=d/'models/mine.yaml'; mf.write_text('model: {name: mine, extends: asm1}\nparameters:\n  muH: {value: 5.0}\n')
    f=d/'flowsheet.yaml'; f.write_text(f.read_text().replace('asm1: {source: shipped}','mine: {source: models/mine.yaml}').replace('model: asm1','model: mine')); e=ed(f); print(chk(e)[0]); sel(e,'feed'); print(len(show(e)['composition']))
    mf.write_text('model: {name: mine, extends: asm1}\nparameters:\n  muH: {value: 5.0}\nspecies:\n  - {name: SX, units: g_COD/m3, phase: soluble, composition: {}}\n'); e.follow_disk(); print('checks see it?',e._plant_check[0] is not None, chk(e)[0]); sel(e,'tank'); sel(e,'feed'); print('table rows after external change',len(show(e)['composition'])); e.open(f); sel(e,'feed'); print('after Open again',len(show(e)['composition']))
    mf.write_text('model: {name: mine, extends: asm1}\nparameters:\n  muH: {value: oops}\n'); e.follow_disk(); print('model broken on disk; Checks say',chk(e)[0], {u:e._check_unit(u) for u in e.doc.units})
def species():
    # add species + reaction, compare with hand-written YAML
    d=tank('u3'); e=ed(d/'flowsheet.yaml'); e.open_model('asm1'); e.add_model_species(e._model.draft,'SMIC'); dr=newdraft(e); s=dr['species'][-1]; print(s); s['composition']={'COD':'1.0','N':''}; s['default_concentration']='2'
    dr=mf_.add_reaction(dr,[x['name'] for x in dr['species']]); r=dr['reactions'][-1]; r['name']='ox_mic'; r['rate']='kmic*[SMIC]*[SO]/(KOH+[SO])*[XB_H]'; st(r,'SMIC')['value']='-1'; st(r,'SO')['value']='-1/1'; e._model.draft=dr
    e.add_model_parameter(dr,'kmic'); dr=newdraft(e); p=dr['parameters'][-1]; p['value']='0.01'; p['units']='m3/(g_COD*d)'
    e.apply_model(dr); print(st_dlg(e),e.state.message); e.answer_model_dialog('save','asm1_mic'); print(e.state.message); print((d/'models/asm1_mic.yaml').read_text())
    (d/'hand.yaml').write_text("""model: {name: hand, extends: asm1}
species: [{name: SMIC, units: g_COD/m3, phase: soluble, default_concentration: 2.0, composition: {COD: 1.0}}]
parameters: {kmic: {value: 0.01, units: m3/(g_COD*d)}}
reactions: [{name: ox_mic, rate: "kmic*[SMIC]*[SO]/(KOH+[SO])*[XB_H]", stoichiometry: {SMIC: -1, SO: -1}}]
""")
    import jax.numpy as jnp
    out=[]
    for f in ('models/asm1_mic.yaml','hand.yaml'):
        m=aquakin.load_model_from_file(d/f); c=m.concentrations({'SO':2.0,'SNH':20.0,'SS':50.0,'XB_H':1000.0,'SMIC':3.0},base='default'); out.append(np.asarray(m.dCdt(c,m.default_parameters(),m.condition_arrays({}) if hasattr(m,'condition_arrays') else {},0)))
    print('same rates',np.array_equal(*out),out[0][-1], -0.01*3*2/2.2*1000)
def conds():
    d=tank('u4'); e=ed(d/'flowsheet.yaml'); print(e._model.document, e.state.model_choices); e.open_model('asm1'); print(e.state.model_names); print([ (s['name'],s['title']) if 'title' in s else s for s in e.state.model_sets][:3])
    dr=newdraft(e)
    # duplicate parameter names, name collisions
    for nm in ('muH','SS','T','kNew','k New','1k','exp'):
        q=mf_.add_parameter(dr,nm); q['parameters'][-1]['value']='1'; print(nm,[z['error'][:150] for z in e.worker.request('check_model_edits',model='asm1',path=None,edits=mf_.edits(e._model.document,q))['errors']], mf_.edits(e._model.document,q))
for f in (undo_model,stale,species,conds): T(f)
