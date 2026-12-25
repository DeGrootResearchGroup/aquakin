import json,sys,warnings; warnings.filterwarnings('ignore')
import numpy as np, aquakin, jax.numpy as jnp
v=set(sys.argv[1].split('+'))
import aquakin.core.ph_solver as ps
if 'noco3' in v: ps._PK_BASE['co3_2']=(60.,0.)
from aquakin.plant.bsm import *; from aquakin.plant.bsm.bsm2 import *; from aquakin.plant.bsm import bsm2_warm_start
from aquakin.plant.metrics import derived_TSS
a1=bsm2_asm1_model(); ad=aquakin.load_model('adm1'); pl=build_bsm2(asm1_model=a1,adm1_model=ad,settler_interface_flux='takacs')
pl.add_influent('feed',bsm2_constant_influent(a1,T=BSM2_CONSTANT_INFLUENT_T if 'T' in v else None))
p=bsm2_parameters(a1,ad)
if 'pka' in v:
    pp=pl.parameter_values(); 
    p=pl._coerce_params(p).at[pl.parameter_index('adm1.pKa_IN')].set(8.954564881017502)
ss=pl.steady_state(p,y0=bsm2_warm_start(pl)); print('converged',bool(ss.converged)); st=pl.states_by_unit(ss.state); o={}
for k in ('tank1','tank2','tank3','tank4','tank5'): o[k]={s:float(st[k][i]) for s,i in a1.species_index.items()}
o['digester']={s:float(st['digester'][i]) for s,i in ad.species_index.items()}
for k,x in pl.outputs_at(0.,ss.state,p).items(): o['.'.join(k)]={**{s:float(x.C[i]) for s,i in x.model.species_index.items()},'Q':float(x.Q)}
json.dump(o,open(f'ab2_{sys.argv[1]}.json','w')); print(o['tank5']); print(o['digester']['S_ac']); print([k for k in o])
