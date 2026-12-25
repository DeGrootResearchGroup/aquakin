import json,sys,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'/home/user/aquakin')
import numpy as np, aquakin.core.ph_solver as ps
v=set(sys.argv[1].split('+'))
if 'noco3' in v: ps._PK_BASE['co3_2']=(60.,0.)
import aquakin, jax.numpy as jnp, diffrax, jax
from tests.validation.test_adm1_bsm2_steadystate import _cstr_rhs
from tests.validation.bsm2_digester_reference import *
net=aquakin.load_model('adm1')
if 'pka' in v:
    _d=net.default_parameters; P=np.array(_d()); P[net.param_index['pKa_IN']]=9.25-51965/8.3145*(1/298.15-1/308.15)/np.log(10); object.__setattr__(net,'default_parameters',lambda:jnp.asarray(P)); print('pKa_IN',P[net.param_index['pKa_IN']])
rhs,_,_=_cstr_rhs(net)
s=diffrax.diffeqsolve(diffrax.ODETerm(rhs),diffrax.Kvaerno5(),0.,600.,None,jnp.asarray(state_vector(net,REFERENCE_SS)),stepsize_controller=diffrax.PIDController(rtol=1e-9,atol=1e-12),max_steps=300000,saveat=diffrax.SaveAt(t1=True))
y=np.asarray(s.ys[-1]); o={k:float(y[i]) for k,i in net.species_index.items()}
o['pH']=float(net.derived_condition_fn(jnp.asarray(y),net.default_parameters(),net.default_conditions().fields,0)['pH'])
RT=.083145*308.15; pv=.0313*np.exp(5290*(1/298.15-1/308.15)); o['q_gas']=5e4*(RT*(o['S_gas_h2']/16+o['S_gas_ch4']/64+o['S_gas_co2'])+pv-1.013)
json.dump(o,open(f'aqdig_{sys.argv[1]}.json','w')); print(sys.argv[1],o['pH'],o['S_ac'],o['S_IC'],o['q_gas'])
