from h import *
import yaml, traceback
def T(f):
    print('=====',f.__name__)
    try: f()
    except Exception: traceback.print_exc(limit=6)
def dialog_dups():
    d=project('bsm1'); e=ed(d/'flowsheet.yaml'); e.refresh_studies(); e.new_study(); e.set_study_kind('scenarios',{})
    dr=json.loads(json.dumps(e.state.study_draft))
    R=lambda n,v:{'name':n,'values':[{'name':a,'value':b} for a,b in v],'influents':[]}
    dr['scenarios']=[R('high load',[('asm1.muH','6')]),R('high load',[('asm1.muH','2')]),R('typo',[('','3')])]
    e.save_study_dialog('sc','scenarios',dr); print(e.state.message,'|',e.state.study_error); print((d/'studies/sc/study.yaml').read_text())
def rename_stream_used():
    d=project('bsm1'); e=ed(d/'flowsheet.yaml'); print(e.doc.meta['streams']); e.refresh_studies(); print([(s['name'],s['state'],s['reasons']) for s in e.state.studies])
    sel(e,'clarifier'); r=rows(e); print([ (x['key'],x['value']) for x in r if 'stream' in x['key']])
    e.apply_form(setr(e,stream__overflow='')); print(e.doc.meta['streams']); print(e._check_plant()); e.undo(); print(e.doc.meta['streams'])
    e.on_remove({'nodes':['clarifier'],'edges':[]}); print(e.doc.meta['streams'], e.doc.meta.get('effluent_endpoint')); e.undo(); print(e.doc.meta['streams'],len(e.doc.connections))
def endpoint_port_rename():
    d=project('bsm1'); e=ed(d/'flowsheet.yaml'); print('ep',e.doc.meta.get('influent_endpoint'),e.doc.meta.get('effluent_endpoint'))
    sel(e,'clarifier'); r=setr(e,overflow_port='top'); ok=e.apply_properties(r); print(ok,e.state.confirm_open,e.state.confirm_lines,e.state.message); 
    print(e.doc.meta['streams'],'eff',e.doc.meta.get('effluent_endpoint'), e._check_plant())
def port_rename_wired():
    d=project('bsm1'); e=ed(d/'flowsheet.yaml'); sel(e,'tank5_split')
    ok=e.apply_properties(setr(e,remainder_port='x')); print(ok,e.state.confirm_lines); e.cancel_apply()
def swap_ports():
    d=project('bsm1'); e=ed(d/'flowsheet.yaml'); u='underflow_split'; sel(e,u); print(show(e))
def undo_stack():
    d=project('bsm1'); e=ed(d/'flowsheet.yaml'); import random
    random.seed(1); base=e._snapshot(); snaps=[]
    ops=[lambda:(sel(e,'tank1'),e.apply_form(setr(e,volume=str(random.randint(500,2000))))),
         lambda:e.on_move([{'id':'tank2','position':{'x':random.randint(0,99),'y':5}}]),
         lambda:e.on_remove({'nodes':[random.choice(list(e.doc.units))],'edges':[]}) if len(e.doc.units)>6 else None,
         lambda:e.on_dropped({'kind':random.choice(['cstr','mixer','sensor','digester']),'position':{'x':1,'y':1}}),
         lambda:e.set_plant_option('recycle_passes',str(random.randint(3,9))),
         lambda:(sel(e,'influent') , e.apply_form(setr(e,stream__out='raw%d'%random.randint(1,99)))) if 'influent' in e.doc.units else None]
    bad=0
    for k in range(40):
        n=len(e._history); s=e._snapshot(); 
        try: random.choice(ops)()
        except Exception as x: print('op err',type(x),x); continue
        if len(e._history)==n+1: snaps.append(s)
        elif e._snapshot()!=s: print('CHANGE WITHOUT HISTORY',len(e._history)-n)
    while e._history:
        e.undo(); 
        if e._snapshot()!=snaps.pop(): bad+=1
    print('bad',bad,'back to base',e._snapshot()==base,'unsaved',e._unsaved())
for f in (dialog_dups,rename_stream_used,endpoint_port_rename,port_rename_wired,swap_ports,undo_stack): T(f)
