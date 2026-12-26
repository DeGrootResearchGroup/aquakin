import warnings,aquakin,numpy as np,jax.numpy as jnp
from aquakin.plant import *
from aquakin.plant.bsm import build_bsm1
m=aquakin.load_model_from_file('/opt/trial/users/07_simulator/asm1_iss.yaml')
for T in (True,False):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        p=build_bsm1(m,use_takacs=T); p.add_influent('feed',m.influent({'SI':30.0,'SS':69.5,'XI':51.2,'XS':202.32,'XB_H':28.17,'SNH':31.56,'SND':6.95,'XND':10.59,'SALK':7.0,'XISS':45.0},Q=18446.))
        print('takacs',T,'check:',p.check().summary()); s=p.steady_state(); sol=aquakin.PlantSolution(t=jnp.zeros(1),state=s.state[None,:],plant=p,params=p.default_parameters())
        e=p.evaluate(sol); ef=p.stream(sol,'effluent')
        print('effluent XISS',float(ef.C_named('XISS')[0]),'evaluate TSS',e.effluent['TSS'],'MLSS',e.sludge['MLSS'],'tank5 XISS',p.named_state(s.state)['tank5']['XISS'],[str(x.message)[:150] for x in w])
