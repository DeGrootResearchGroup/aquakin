from h import *
import aquakin, numpy as np
D={'v0':474.0,'vmax':250.0,'rh':0.000576,'rp':0.00286,'fns':0.00228,'X_threshold':3000.0}
for clock,edit in (('hc_d',{}),('hc_d',{'rp':0.00287}),('hc_h',{}),('hc_h',{'rp':0.00287})):
    f=W/clock/'flowsheet.yaml'; e=ed(f); c='clarifier1'; k=24. if clock=='hc_h' else 1.
    if edit: print(ap(e,c,settling_params=[{'name':n,'value':repr(v)} for n,v in {**D,**edit}.items()]),e._check_unit(c),chk(e))
    g=W/clock/'e.yaml'; g.unlink(missing_ok=True); e.save(path=g)
    p=aquakin.Plant.from_spec(g); s=p.solve((0.,20.*k),t_eval=np.array([20.*k])); print(clock,edit,'effluent XB_H',float(p.stream(s,'effluent').C_named('XB_H')[-1]))
