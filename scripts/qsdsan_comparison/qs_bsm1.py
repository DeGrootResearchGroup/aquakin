import json,sys,warnings; warnings.filterwarnings('ignore')
import numpy as np
from exposan.bsm1 import system as b
bsm=sys.argv[1]=='bsm'
s=b.create_system(bsm1_stoichiometry=bsm); s.simulate(state_reset_hook='reset_cache',t_span=(0,60),method='BDF',rtol=1e-3,atol=1e-3)
from ptc import steady; steady(s,rep=1)
u=s.flowsheet.unit; o={}
for k,n in zip(('tank1','tank2','tank3','tank4','tank5'),('A1','A2','O1','O2','O3')): o[k]={i:float(v) for i,v in u[n].state.items()}
c=u.C1.components
for nm,w in (('eff',0),('ras',1),('was',2)):
    x=u.C1.outs[w].state; o[nm]={i:float(v) for i,v in zip([*c.IDs,'Q'],x)}
o['TSS']=[float(v) for v in u.C1._state[-10:]]; o['i_mass']={i:float(v) for i,v in zip(c.IDs,c.i_mass)}
d=max(float(np.abs(u[n]._dstate[:-1]).max()) for n in('A1','A2','O1','O2','O3')); json.dump(o,open(f'qb1_{sys.argv[1]}.json','w')); print(sys.argv,'max dC/dt',d,o['tank5'])
