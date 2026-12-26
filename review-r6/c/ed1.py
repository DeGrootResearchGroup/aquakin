from h import *
import yaml, traceback
def T(f):
    print('=====',f.__name__)
    try: f()
    except Exception: traceback.print_exc(limit=4)
def load(d,n='flowsheet.yaml'): return yaml.safe_load((d/n).read_text())
def undo_after_save():
    d=project(); e=ed(d/'flowsheet.yaml'); sel(e,'tank3')
    r=setr(e,aeration__value='100'); e.apply_form(r); e.save(); print(e.state.message, load(d)['units']['tank3']['aeration']['kla'])
    e.undo(); print('undone', e.doc.units['tank3'].settings['aeration']['kla'], 'form', show(e)['aeration.value'],'unsaved',e._unsaved()); e.save(); print(load(d)['units']['tank3']['aeration']['kla'])
def saveas_undo():
    d=project(); (d/'data').mkdir(); 
    import numpy as np
    (d/'data/inf.csv').write_text('t,Q,SS,XS,SNH,XB_H,SALK\n0,18446,60,200,30,28,7\n14,18446,60,200,30,28,7\n')
    e=ed(d/'flowsheet.yaml'); sel(e,'influent')
    r=rows(e)
    for x in r:
        if x['key']=='series': x['value']='data/inf.csv'
        if x['key'] in('Q','T'): x['value']=''
        if x['key']=='composition':
            for y in x['value']: y['value']=''
    e.apply_form(r); print(e.state.message, e.state.sel_errors, e._check_unit('influent')); e.save(); print(e.state.message)
    print('series set', e.doc.units['influent'].settings)
    d2=W/'other'; shutil.rmtree(d2,ignore_errors=True); d2.mkdir()
    sel(e,'tank1'); e.apply_form(setr(e,volume='900'))
    e.save(path=d2/'flowsheet.yaml'); print(e.state.message, e.doc.base_dir, list(d2.rglob('*')))
    e.undo(); print(e.doc.units['influent'].settings.get('series'), e._check_unit('influent')); e.save(path=d2/'flowsheet.yaml'); print(e.state.message)
def model_swap():
    d=project(); e=ed(d/'flowsheet.yaml'); 
    print('params',len(e.doc.model_parameters('asm1')))
    e.doc.units['influent'].settings['Q']
    for u in list(e.doc.units):
        if 'model' in e.doc.units[u].settings: 
            s=dict(e.doc.units[u].settings); s['model']='asm3'; e.doc.apply(u,s,e.doc.units[u].label)
    print(list(e.doc.to_spec()['models'].items())[:2])
def numbers():
    d=project(); e=ed(d/'flowsheet.yaml'); sel(e,'tank1')
    for v in ['1e3',' 1000 ','1,000','1000,5','-5','1_000','0x10','1e999','nan','','1000 m3','１０００','+7','1.5e+03']:
        e.apply_form(setr(e,volume=v)); print(repr(v),'->',e.doc.units['tank1'].settings.get('volume'),e.state.sel_errors, e._check_unit('tank1')); 
    sel(e,'influent')
    for v in ['18446,5','1.8e4','18 446','inf','nan','2*18446','','-100','0x10','1_8446']:
        e.apply_form(setr(e,Q=v)); print('Q',repr(v),'->',repr(e.doc.units['influent'].settings.get('Q')),e.state.sel_errors, e._check_unit('influent'))
    print([n for n in e.doc.units])
    sel(e,'tank5_split'); print(show(e))
    for v in ['internal_recycle: 1, internal_recycle: 55338','internal_recycle=5','internal_recycle: 55,338','internal_recycle: 5; x: 3']:
        e.apply_form(setr(e,output_port_flows=v)); print(repr(v),e.doc.units['tank5_split'].settings.get('output_port_flows'),e.state.sel_errors, e._check_unit('tank5_split'),e.state.confirm_open)
        if e.state.confirm_open: e.cancel_apply()
def aer():
    d=project(); e=ed(d/'flowsheet.yaml'); sel(e,'tank3')
    r=setr(e,aeration__value=''); e.apply_form(r); print('cleared kla ->',e.doc.units['tank3'].settings['aeration']['kla'],show(e)['aeration.value'])
    r=rows(e); i=[k for k,x in enumerate(r) if x['key']=='aeration.mode'][0]
    e.reshape_form(r,i,'do_setpoint'); print({k:v for k,v in show(e).items() if 'aer' in k}, e.doc.units['tank3'].settings['aeration'], e._check_unit('tank3'))
    r=setr(e,aeration__value='2'); 
    e.reshape_form(r,i,'kla'); print({k:v for k,v in show(e).items() if 'aer' in k},e.doc.units['tank3'].settings['aeration'], e._check_unit('tank3'))
    e.reshape_form(rows(e),i,'none'); print(e.doc.units['tank3'].settings['aeration']); e.reshape_form(rows(e),i,'kla'); print(e.doc.units['tank3'].settings['aeration'])
for f in (undo_after_save,saveas_undo,model_swap,numbers,aer): T(f)
