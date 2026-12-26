from h import *
import aquakin
d=project('bsm1','bT'); f=d/'flowsheet.yaml'; e=ed(f); print({u:x.settings['conditions'] for u,x in e.doc.units.items() if x.settings.get('conditions')}, [x.settings.get('T') for x in e.doc.units.values() if x.kind=='influent'])
def run(g):
    p=aquakin.Plant.from_spec(g); y=p.steady_state(); s=p.stream(y,'effluent') if False else None
    import numpy as np; r=p.solve((0.,1.),t_eval=np.array([1.]),y0=y.state); print(g.name,'effluent SNH',round(float(p.stream(r,'effluent').C_named('SNH')[-1]),3))
for u,x in e.doc.units.items():
    if x.kind=='cstr': print(u,ap(e,u,conditions__T='283.15'))
print('checks',chk(e)); g=d/'cold.yaml'; e.save(path=g); run(f); run(g)
