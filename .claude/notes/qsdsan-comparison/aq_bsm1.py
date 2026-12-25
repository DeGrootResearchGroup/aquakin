import json,sys,warnings; warnings.filterwarnings('ignore')
import numpy as np, aquakin
from aquakin.plant.bsm import build_bsm1, bsm1_parameters
from aquakin.plant.bsm.bsm1 import BSM1_Q_AVG
from aquakin.plant.metrics import derived_TSS
m=aquakin.load_model('asm1'); pl=build_bsm1(m,settler_interface_flux='takacs')
F=dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,SNH=31.56,SND=6.95,XND=10.59,SALK=7.)
pl.add_influent('feed',m.influent(F,Q=BSM1_Q_AVG),to=pl.influent_endpoint)
p=bsm1_parameters(pl); ss=pl.steady_state(p,tol=1e-10) if 'tol' in pl.steady_state.__code__.co_varnames else pl.steady_state(p)
print('converged',bool(ss.converged)); st=pl.states_by_unit(ss.state); o={}
for k in ('tank1','tank2','tank3','tank4','tank5'): o[k]={s:float(st[k][i]) for s,i in m.species_index.items()}
out=pl.outputs_at(0.,ss.state,p); print(list(out))
for k,v in out.items():
    if 'settler' in k[0] or 'clarifier' in k[0] or 'underflow' in k[0]: o['.'.join(k)]={**{s:float(v.C[i]) for s,i in m.species_index.items()},'Q':float(v.Q),'TSS':float(derived_TSS(v.C,m))}
json.dump(o,open('ab1.json','w')); print(o['tank5']); print({k:(v['TSS'],v['Q']) for k,v in o.items() if 'TSS' in v})
