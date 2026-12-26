from h import *
import aquakin, numpy as np
from aquakin.plant.cstr import CSTRUnit
warnings.simplefilter('always')
m=aquakin.load_model('wats_sewer'); c=dict(m.default_conditions_dict()) if hasattr(m,'default_conditions_dict') else {'T':20.,'A_V':56.7,'X_BF':10.}
feed=dict(zip(m.species,map(float,m.default_concentrations())))
for lab,T,Tc in (('no feed T',None,20.),('feed 293.15 K',293.15,20.),('condition 293.15 (left from asm1)',None,293.15),('feed 283.15',283.15,20.)):
    try:
        p=aquakin.Plant('w',time_unit='d'); p.add_unit(CSTRUnit(name='t',input_port_names=['in'],model=m,volume=100.,conditions=dict(c,T=Tc)))
        p.add_influent('f',m.influent(feed,Q=500.,**({} if T is None else {'T':T})),to='t.in')
        s=p.solve((0.,2.),t_eval=np.array([2.])); print(lab,'sumS',float(s.C_named('t','sumS')[-1]),'S_B',float(s.C_named('t','S_B')[-1]))
    except Exception as x: print(lab,type(x).__name__,str(x)[:200])
