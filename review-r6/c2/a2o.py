"""A2O on ASM2d: aquakin's own plant, and the same file with its clarifier replaced by one placed in the editor."""
from h import *
import aquakin, numpy as np
from aquakin.plant import build_a2o
from aquakin.plant.bsm import *
import aquakin.plant as ap_
m=aquakin.load_model('asm2d'); p=build_a2o(m); from aquakin.plant import a2o_influent
p.add_influent('feed',a2o_influent(m)); d=W/'a2o'; shutil.rmtree(d,ignore_errors=True); d.mkdir(); p.to_spec(d/'flowsheet.yaml')
e=ed(d/'flowsheet.yaml'); c=[u for u,x in e.doc.units.items() if x.kind=='clarifier'][0]; old=e.doc.units[c].settings; print({k:old[k] for k in old if k in('area','height','underflow_Q','particulate_species','tss_factors','tss_factors_per_model_unit','composition_mode','soluble_holdup','init_underflow_Q')})
con=[x for x in e.doc.connections if c in (x[0],x[2])]; names=dict(e.doc.stream_names(c)); print(con,names)
e.on_remove({'nodes':[c],'edges':[]}); e.on_dropped({'kind':'clarifier','position':{'x':0,'y':0}}); n=e.state.selected
print(ap(e,n,area=repr(old['area']),height=repr(old['height']),underflow_Q=repr(old['underflow_Q']) if not isinstance(old['underflow_Q'],str) else old['underflow_Q'],init_underflow_Q=str(old.get('init_underflow_Q') or ''),**{f'stream__{k}':v for k,v in names.items()}))
for a,b,x,y in con: e.on_connect({'source':n if a==c else a,'sourceHandle':b,'target':n if x==c else x,'targetHandle':y})
print('Checks tab:',chk(e)); e.save(path=d/'editor.yaml'); print(e.state.message)
s=yaml.safe_load((d/'editor.yaml').read_text()); s['units'][n].update(tss_factors=old['tss_factors'],tss_factors_per_model_unit=True); (d/'editor_right.yaml').write_text(yaml.safe_dump(s,sort_keys=False))
for f in ('editor.yaml','editor_right.yaml'):
    t0=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); q=aquakin.Plant.from_spec(d/f); r=q.solve((0.,60.),t_eval=np.array([60.]))
    ef=q.stream(r,'effluent'); tank=[u for u,x in e.doc.units.items() if x.kind=='cstr'][-1]
    print(f,'effluent',{k:round(float(ef.C_named(k)[-1]),3) for k in ('XTSS','SNH4','SNO3','SPO4','XH')},tank,'XTSS',round(float(r.C_named(tank,'XTSS')[-1]),0),'warnings',[str(x.message)[:150] for x in w],round(time.time()-t0,1))
