import warnings; warnings.simplefilter('always')
from h import *
import numpy as np, aquakin, yaml, traceback
base='''format: 2
name: small
options: {time_unit: d}
models: {%(m)s: {source: shipped}}
units:
  feed: {kind: influent, model: %(m)s, Q: 1000.0, T: 293.15, composition: {%(c)s}}
  mix: {kind: mixer, model: %(m)s, input_port_names: [a, b]}
  tank: {kind: cstr, model: %(m)s, volume: 1000.0, conditions: {T: 293.15}, aeration: {do_setpoint: 1.0, species: %(o)s}}
  settler: {kind: %(k)s, model: %(m)s, %(extra)s, particulate_species: [%(p)s]}
  split: {kind: setpoint_splitter, model: %(m)s, output_port_flows: {ras: 1000.0}, remainder_port: was}
connections: [feed.out -> mix.a, split.ras -> mix.b, mix.out -> tank.in, tank.out -> settler.inlet, settler.underflow -> split.in]
streams: {effluent: settler.overflow}
'''
def run(f,sp,tag):
    p=aquakin.Plant.from_spec(f)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); s=p.solve((0.,60.),t_eval=np.array([60.])); 
    e=p.stream(s,'effluent'); g=lambda k:float(np.asarray(e.C_named(k))[-1])
    print(' ',tag,{k:round(g(k),3) for k in sp},'tank',{k:round(float(np.asarray(s.C_named('tank',k))[-1]),2) for k in sp if k[0]=='X'},'warn',[str(x.message)[:100] for x in w])
def asm3():
    a=dict(m='asm3_2step',o='SO2',c='SS: 60, XS: 120, SNH4: 40, XH: 20, XAOB: 1, XNOB: 1, SALK: 0.007',k='ideal_clarifier',extra='capture_efficiency: 0.998, underflow_Q: 1030.0',p='XI, XS, XH, XSTO, XAOB, XNOB, XSS')
    d=W/'a3'; shutil.rmtree(d,ignore_errors=True); d.mkdir(parents=True); f=d/'flowsheet.yaml'; f.write_text(base%a)
    for new,x in (('asm3_2step_anammox','XAMX'),('asm3_2step_comammox','XCMX')):
        f.write_text(base%a); e=ed(f); assert e.doc.units,e.state.message; sel(e,'tank'); r=rows(e); i=[k for k,z in enumerate(r) if z['key']=='model'][0]
        e.reshape_form(r,i,new); e.use_model('asm3_2step',new); print(e.state.message)
        print(' unit errs',{u:z for u in e.doc.units if (z:=e._check_unit(u))}); pc=e._check_plant(); print(' plant',pc.get('ok'),pc.get('error'),pc.get('warnings'),pc.get('unit_issues')); 
        sel(e,'settler'); print(' settler shows',show(e)['particulate_species'], 'suggestions', [z.get('items') for z in rows(e) if z['key']=='particulate_species'][0][-3:])
        s=e.doc.units['feed'].settings; s['composition'][x]=1.0; e.save(); print(' save',e.state.message)
        run(f,['SNH4','SNO2','SNO3',x,'XH'],'as switched')
        y=yaml.safe_load(f.read_text()); y['units']['settler']['particulate_species'].append(x); g=d/'fix.yaml'; g.write_text(yaml.safe_dump(y)); run(g,['SNH4','SNO2','SNO3',x,'XH'],'fixed')
def drops():
    d=W/'dr'; shutil.rmtree(d,ignore_errors=True); shutil.copytree(C/'tpl/tank',d); e=ed(d/'flowsheet.yaml')
    for k in ('clarifier','ideal_clarifier','primary_clarifier','thickener','mbr','sbr'):
        try: e.on_dropped({'kind':k,'position':{'x':0,'y':0}}); u=e.state.selected; print('drop',k,{a:b for a,b in e.doc.units[u].settings.items() if 'species' in a})
        except Exception as x: print(k,repr(x)[:200])
def unset():
    # hand written, own model extending asm1 with an extra particulate, list unset
    d=W/'un'; shutil.rmtree(d,ignore_errors=True); (d/'models').mkdir(parents=True)
    (d/'models/my.yaml').write_text('model: {name: my, extends: asm1}\nspecies:\n- {name: XMIC, units: g_COD/m3, phase: particulate, default_concentration: 0.0, composition: {COD: 1.0}}\n')
    for k,ex in (('ideal_clarifier','capture_efficiency: 0.998, underflow_Q: 1030.0'),('clarifier','area: 100.0, height: 4.0, underflow_Q: 1030.0'),('mbr',None)):
        t=base%dict(m='my',o='SO',c='SS: 60, XS: 120, SNH: 30, XB_H: 20, XB_A: 1, XMIC: 5, SALK: 7',k=k,extra=ex or '',p=''); t=t.replace(', particulate_species: []','').replace('source: shipped','source: models/my.yaml')
        if k=='mbr':
            y=yaml.safe_load(t); print({s.name:s.default for s in __import__('aquakin.plant.catalog',fromlist=['x']).unit_kind('mbr').settings if s.required or 'species' in s.name}); continue
        f=d/'f.yaml'; f.write_text(t); 
        with warnings.catch_warnings(record=True) as w: 
            warnings.simplefilter('always'); p=aquakin.Plant.from_spec(f)
        print(k,'load warnings',[str(x.message)[:100] for x in w], p.units['settler'].particulate_species); run(f,['XMIC','XB_H'],'unset '+k)
def newsp():
    d=W/'ns'; shutil.rmtree(d,ignore_errors=True); d.mkdir(); f=d/'flowsheet.yaml'; f.write_text(base%dict(m='asm1',o='SO',c='SS: 60, XS: 120, SNH: 30, XB_H: 20, XB_A: 1, SALK: 7',k='ideal_clarifier',extra='capture_efficiency: 0.998, underflow_Q: 1030.0',p='XS, XI, XB_H, XB_A, XP, XND'))
    e=ed(f); e.open_model('asm1'); e.add_model_species(e._model.draft,'XMIC'); e.apply_model(e._model.draft); s=e.state
    print('dialog open',s.model_dialog_open,'refs',s.model_dialog_references,'warn',s.model_dialog_warning,'err',s.model_errors); e.answer_model_dialog('save','mymic'); print(s.message); print(e.doc.units['settler'].settings, e._check_plant()); sel(e,'settler'); print(show(e)['particulate_species'])
for f in (asm3,drops,unset,newsp):
    print('=====',f.__name__)
    try: f()
    except Exception: traceback.print_exc()
