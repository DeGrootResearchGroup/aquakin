import sys, numpy as np, aquakin, warnings
warnings.simplefilter('ignore')
from aquakin.plant.cstr import Aeration
from aquakin.plant.ifas import IFASUnit
m=aquakin.load_model('asm1'); feed={s:float(v) for s,v in zip(m.species,m.default_concentrations())}
for lab,kw in (('shared default',{}),('ref_T/none',{'boundary_layer':1e-4,'boundary_diffusivity':1e-4,'diffusivity':1e-4})):
  for nl in (8,16,32):
    p=aquakin.Plant('p',time_unit='d'); p.add_unit(IFASUnit('u',m,1000.,['in'],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=5e-4,n_layers=nl,conditions={'T':293.15},aeration=Aeration(kla=100.),**kw)); p.add_influent('f',m.influent(feed,Q=2000.),to='u.in')
    s=p.solve((0.,.77),t_eval=np.array([.77])); print(lab,nl,{k:round(float(s.C_named('u',k)[-1]),3) for k in('SNO','SO','SNH')},flush=True)
