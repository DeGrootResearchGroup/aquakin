from h import *
import aquakin, numpy as np
d=project('bsm2','b2T'); f=d/'flowsheet.yaml'; e=ed(f); T0={u:x.settings['conditions'] for u,x in e.doc.units.items() if x.settings.get('conditions')}; print(T0)
for u,x in list(e.doc.units.items()):
    if x.kind=='cstr': ap(e,u,conditions__T='283.15')
print('checks',chk(e)); g=d/'cold.yaml'; e.save(path=g)
out=[]
for h_ in (f,g):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); p=aquakin.Plant.from_spec(h_); s=p.solve((0.,2.),t_eval=np.array([2.])); out.append([np.asarray(s.C_named(u,'SNH'))[-1] for u,x in e.doc.units.items() if x.kind=='cstr']); print(h_.name,out[-1],[str(x.message)[:100] for x in w],flush=True)
t='tank5'; print({k:v for k,v in e.doc.units[t].settings.items() if k=='aeration'}); sel(e,t); print('form rows',{k:v for k,v in show(e).items() if 'aer' in k})
