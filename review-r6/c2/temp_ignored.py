from h import *
import aquakin, numpy as np
d=tank('T1'); f=d/'flowsheet.yaml'
def run(tag,g):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); p=aquakin.Plant.from_spec(g); s=p.solve((0.,20.),t_eval=np.array([20.]))
    print(tag,'SNH',round(float(s.C_named('tank','SNH')[-1]),4),[str(x.message)[:300] for x in w])
for Tt,Tf in (('293.15','293.15'),('283.15','293.15'),('283.15',''),('283.15','283.15')):
    e=ed(f); ap(e,'tank',conditions__T=Tt); ap(e,'feed',T=Tf); g=d/'g.yaml'; g.unlink(missing_ok=True); print(chk(e)); e.save(path=g); run(f'tank T {Tt}, feed T {Tf!r}',g)
sel(e,'tank'); r=[x for x in rows(e) if x['key']=='conditions.T'][0]; print(r)
# DO setpoint / kla temperature etc: aeration value shown vs used
