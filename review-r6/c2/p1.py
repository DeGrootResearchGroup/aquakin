from h import *
exec(open('m2.py').read().split('def undo_model')[0].split('from h import *')[1])
from aquakin.study import run_study
def study_after_model():
    d=tank('sm'); p=d/'studies/a'; p.mkdir(parents=True); (p/'study.yaml').write_text(yaml.safe_dump({'study':{'kind':'simulate','streams':['effluent'],'parameters':{'asm1.muA':0.5}}}))
    p=d/'studies/b'; p.mkdir(parents=True); (p/'study.yaml').write_text(yaml.safe_dump({'study':{'kind':'scenarios','streams':['effluent'],'scenarios':{'x':{},'y':{'asm1.muA':0.5}}}}))
    e=ed(d/'flowsheet.yaml'); e.open_model('asm1'); dr=newdraft(e); par(dr,'bA')['value']='0.06'; e.apply_model(dr); print(st_dlg(e)); e.answer_model_dialog('save','asm1_x'); e.refresh_studies(); print([(s['name'],s['state'],s['reasons'],s.get('notes')) for s in e.state.studies])
    for n in 'ab':
        try: r=run_study(d/'studies'/n); print(n,r.state); print((d/f'studies/{n}/results').exists() and [x.name for x in (d/f'studies/{n}/results').iterdir()])
        except Exception as x: print(n,type(x).__name__,str(x)[:300])
def adm():
    d=project('bsm2','ad'); e=ed(d/'flowsheet.yaml'); e.open_model('adm1'); dr=newdraft(e); print([ (p['name'],p['value']) for p in dr['parameters']][:6]); dr['parameters'][0]['value']=repr(float(dr['parameters'][0]['value'])*1.01); e.apply_model(dr); print(st_dlg(e)); e.answer_model_dialog('save','adm1_x'); print(e.state.message); print(chk(e), e.unit_errors(), [e._check_unit(u) for u,x in e.doc.units.items() if x.settings.get('model')=='adm1_x'])
def both_dup():
    # two tanks: the same model edited, one param set name etc: labels
    d=tank('lab'); e=ed(d/'flowsheet.yaml'); e.on_dropped({'kind':'dosing','position':{'x':0,'y':0}}); u=e.state.selected; print(show(e)); 
    r=rows(e); i=[j for j,x in enumerate(r) if x['key']=='reagent.model'][0]; e.reshape_form(r,i,'asm1'); print(ap(e,u,reagent__composition=[{'species':'SS','value':'400000'}],flow='0.5'),e._check_unit(u)); print({k:v for k,v in show(e).items() if v not in ('',[],None)})
    # change reagent model
    r=rows(e); i=[j for j,x in enumerate(r) if x['key']=='reagent.model'][0]; e.reshape_form(r,i,'asm3'); print(e.doc.units[u].settings['reagent'],e.state.sel_errors)
    print(ap(e,u,setpoint='1.0'),e._check_unit(u)); print(ap(e,u,flow='',setpoint='1.0'),e._check_unit(u),[r['key'] for r in rows(e)]); 
for f in (study_after_model,adm,both_dup): T(f)
