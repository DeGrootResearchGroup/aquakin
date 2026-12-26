from h import *
import aquakin, numpy as np, jax.numpy as jnp
def newdraft(e): return json.loads(json.dumps(e._model.draft))
def rx(dr,n): return next(r for r in dr['reactions'] if r['name']==n)
def st(r,s): return next(x for x in r['stoichiometry'] if x['species']==s)
def par(dr,n,rn=None): return next(p for p in dr['parameters'] if p['name']==n and p['reaction']==rn)
def dC(path,C=None,T=293.15,**over):
    m=aquakin.load_model_from_file(path) if '/' in str(path) else aquakin.load_model(path)
    c=m.default_concentrations() if C is None else m.concentrations(C,base='default')
    p=m.default_parameters()
    return m,np.asarray(m.dCdt(c,p,{k:jnp.asarray([T if k=='T' else 7.0]) for k in ['T']},0) if True else 0)
def st_dlg(e): return dict(open=e.state.model_dialog_open,err=e.state.model_dialog_error,warn=e.state.model_dialog_warning,refs=[r['message'] for r in e.state.model_dialog_references],ferr=e.state.model_errors,gen=e.state.model_general)
def edit_all():
    d=tank('m1'); e=ed(d/'flowsheet.yaml'); e.open_model('asm1'); doc=e._model.document
    print([ (r['name'],[(x['species'],x['value']) for x in r['stoichiometry']]) for r in doc['reactions']][:3]); print([ (p['name'],p['value'],p['units'],p['reaction']) for p in doc['parameters']][:30])
    dr=newdraft(e); r=rx(dr,doc['reactions'][0]['name']); st(r,'SNO')['value']='-0.01'; st(r,'SO')['value']='-0.4925373'; par(dr,'muH')['value']='5.0'
    for v in ['auto','?','-(1-Y_H)/Y_H','-1/2','1e-3','0','- 0.5','−0.5','','0.5*[SS]','{T}']:
        q=json.loads(json.dumps(dr)); st(rx(q,r['name']),'SO')['value']=v; e._model.draft=q; a=e.worker.request('check_model_edits',model='asm1',path=None,edits=__import__('aquakin_ui.model_form',fromlist=['x']).edits(doc,q)); print(repr(v),a['ok'],[z['error'][:200] for z in a['errors']])
    e._model.draft=dr; e.apply_model(dr); print(st_dlg(e)); e.answer_model_dialog('save','asm1_a'); print(e.state.message); print((d/'models/asm1_a.yaml').read_text())
    # second edit: remove a coefficient set earlier, edit a parameter with bounds
    e2=e; dr=newdraft(e2); print('model on show',e2.state.model_name); r2=rx(dr,r['name']); st(r2,'SNO')['value']=''; st(r2,'SO')['value']=next(x['value'] for x in doc['reactions'][0]['stoichiometry'] if x['species']=='SO'); par(dr,'muH')['value']='999'; par(dr,'muH')['units']='1/h'
    e2.apply_model(dr); print(st_dlg(e2),e2.state.message); print((d/'models/asm1_a.yaml').read_text())
    e2.undo(); print('after undo',e2.state.message,e2.doc.meta['models'],{u:x.settings['model'] for u,x in e2.doc.units.items()})
def chain():
    d=tank('m2'); (d/'models').mkdir(); 
    (d/'models/base.yaml').write_text('model: {name: base, extends: asm1}\nparameters:\n  muH: {value: 5.0}\n')
    (d/'models/leaf.yaml').write_text('model: {name: leaf, extends: base.yaml}\nparameters:\n  bH: {value: 0.5}\nreactions:\n  - name: decay_heterotrophs\n    stoichiometry: {XP: 0.1, XS: 0.9}\n')
    f=d/'flowsheet.yaml'; f.write_text(f.read_text().replace('asm1: {source: shipped}','leaf: {source: models/leaf.yaml}').replace('model: asm1','model: leaf')); e=ed(f); print(chk(e)[0]); e.open_model('leaf'); dr=newdraft(e); print(par(dr,'muH')['value'],par(dr,'bH')['value'],[(x['species'],x['value']) for x in rx(dr,'decay_heterotrophs')['stoichiometry'] if x['value']])
    st(rx(dr,'decay_heterotrophs'),'XND')['value']=''; par(dr,'muH')['value']='5.5'; e.apply_model(dr); print(st_dlg(e),e.state.message); print((d/'models/leaf.yaml').read_text()); m=aquakin.load_model_from_file(d/'models/leaf.yaml'); i=m.reaction_names.index('decay_heterotrophs') if hasattr(m,'reaction_names') else None; print(i)
    # external change to base
    b=d/'models/base.yaml'; b.write_text(b.read_text().replace('5.0','9.0')); e.follow_disk(); e.open_model('leaf'); print('muH after base change',par(newdraft(e),'muH')['value'], par(newdraft(e),'muH'))
    dr=newdraft(e); dr=__import__('aquakin_ui.model_form',fromlist=['x']).remove_reaction(dr,[r['name'] for r in dr['reactions']].index('decay_heterotrophs')); e.apply_model(dr); print(st_dlg(e),e.state.message); print((d/'models/leaf.yaml').read_text())
def extmodel():
    d=tank('m3'); (d/'models').mkdir(); mf=d/'models/mine.yaml'; mf.write_text('model: {name: mine, extends: asm1}\nparameters:\n  muH: {value: 5.0}\n')
    f=d/'flowsheet.yaml'; f.write_text(f.read_text().replace('asm1: {source: shipped}','mine: {source: models/mine.yaml}').replace('model: asm1','model: mine')); e=ed(f); print(chk(e)[0]); e.open_model('mine')
    mf.write_text('model: {name: mine, extends: asm1}\nparameters:\n  muH: {value: 5.0}\nspecies:\n  - {name: SX, units: g_COD/m3, phase: soluble, composition: {}}\n'); e.follow_disk(); sel(e,'feed'); print('SX in influent table after external change:','SX' in [x['species'] for x in show(e)['composition']]); 
    e.open(f); sel(e,'feed'); print('  after Open again:','SX' in [x['species'] for x in show(e)['composition']])
    mf.write_text('model: {name: mine, extends: asm1}\nparameters:\n  muH: {value: oops}\n'); e.follow_disk(); print('check after the model file broke',chk(e)[0], e.unit_errors())
    dr=newdraft(e); par(dr,'bH')['value']='0.4'; mf.write_text('model: {name: mine, extends: asm1}\nparameters:\n  muH: {value: 7.0}\n'); e.apply_model(dr); print('apply on changed',e.state.message, st_dlg(e))
for f in (edit_all,chain,extmodel): T(f)
