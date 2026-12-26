from h import *
exec(open('m2.py').read().split('def undo_model')[0].split('from h import *')[1])
import jax.numpy as jnp
src=open('m2.py').read(); 
def stale2():
    d=tank('u5'); (d/'models').mkdir(); mf=d/'models/mine.yaml'; good='model: {name: mine, extends: asm1}\nparameters:\n  muH: {value: 5.0}\n'; mf.write_text(good)
    f=d/'flowsheet.yaml'; f.write_text(f.read_text().replace('asm1: {source: shipped}','mine: {source: models/mine.yaml}').replace('model: asm1','model: mine')); e=ed(f); print('ok',chk(e)[0]); [e._check_unit(u) for u in e.doc.units]
    e.open_model('mine'); mf.write_text(good.replace('5.0','oops')); e.follow_disk(); print('broken on disk; Checks say',chk(e)[0], {u:e._check_unit(u) for u in e.doc.units},'model tab muH',par(e._model.draft,'muH')['value'])
    mf.write_text(good.replace('5.0','9.0')); e.follow_disk(); e.model_edited(newdraft(e)); print('value changed to 9 on disk; model tab still shows',par(e._model.draft,'muH')['value'])
def rates():
    d=W/'u3'; out=[]
    for f in ('models/asm1_mic.yaml','hand.yaml'):
        if f=='hand.yaml': (d/f).write_text("""model: {name: hand, extends: asm1}
species: [{name: SMIC, units: g_COD/m3, phase: soluble, default_concentration: 2.0, composition: {COD: 1.0}}]
parameters: {kmic: {value: 0.01, units: m3/(g_COD*d)}}
reactions: [{name: ox_mic, rate: "kmic*[SMIC]*[SO]/(KOH+[SO])*[XB_H]", stoichiometry: {SMIC: -1, SO: -1}}]
""")
        m=aquakin.load_model_from_file(d/f); c=m.concentrations({'SO':2.0,'SNH':20.0,'SS':50.0,'XB_H':1000.0,'SMIC':3.0},base='defaults'); out.append(np.asarray(m.dCdt(c,m.default_parameters(),{'T':jnp.asarray([293.15])},0)))
    print('same rates',np.array_equal(*out),out[0][-1], -0.01*3*2/2.2*1000, m.species[-1])
def names():
    d=tank('u4'); e=ed(d/'flowsheet.yaml'); e.open_model('asm1'); dr=newdraft(e)
    for nm in ('muH','SS','T','kNew','k New','1k','exp','rho_hydrolysis','pi','muh'):
        q=mf_.add_parameter(dr,nm); q['parameters'][-1]['value']='1'; ed_=mf_.edits(e._model.document,q); print(nm,[z['error'][:150] for z in e.worker.request('check_model_edits',model='asm1',path=None,edits=ed_)['errors']], ed_)
    # named-expression edit effect: edit rate of reaction that goes by rho_hetero_aerobic; other stoich
    print([(r['name'],r['rate']) for r in dr['reactions']]); print(e.state.model_matrix['reactions'][0]['name'] , e.state.model_values['aerobic_growth_heterotrophs'])
def frac():
    # a parameter value typed odd ways
    d=tank('u6'); e=ed(d/'flowsheet.yaml'); e.open_model('asm1')
    for v in ('0.5 ','5e-1','.5','1/2','0,5','-0.5','1_0','٥'):
        dr=newdraft(e); par(dr,'muA')['value']=v; print(repr(v),[z['error'][:120] for z in e.worker.request('check_model_edits',model='asm1',path=None,edits=mf_.edits(e._model.document,dr))['errors']])
    # coefficient text that YAML could mis-read
    for v in ('.5','1e3','1_0','0x1F','yes','null','~','1:30','- 1','{a: 1}','-1 # half','Y_H','012'):
        dr=newdraft(e); st(rx(dr,'aerobic_growth_heterotrophs'),'SO')['value']=v; print(repr(v),[z['error'][:120] for z in e.worker.request('check_model_edits',model='asm1',path=None,edits=mf_.edits(e._model.document,dr))['errors']])
for f in (stale2,rates,names,frac): T(f)
