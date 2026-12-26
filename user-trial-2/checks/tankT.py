import warnings,aquakin,jax.numpy as jnp
from aquakin.plant import *
from aquakin.plant.bsm import build_bsm1
m=aquakin.load_model('asm1',parameter_set='bsm') 
def go(feedT):
    p=aquakin.Plant('p',time_unit='d')
    p.add_unit(aquakin.CSTRUnit('aeration',m,volume=3000.,input_port_names=['f','r'],conditions={'T':288.15},aeration=aquakin.Aeration(kla=200.)))
    p.add_unit(IdealClarifier('c',m,underflow_Q=4100.)); p.add_unit(SetpointSplitter('w',m,{'ras':4000.},remainder_port='was'))
    p.add_influent('f',m.influent({'SI':30.,'SS':70.,'XI':50.,'XS':200.,'XB_H':30.,'SNH':30.,'SND':7.,'XND':10.,'SALK':7.},Q=4000.,**({'T':feedT} if feedT else {})),to='aeration.f')
    p.connect('aeration','c');p.connect('c.underflow','w');p.connect('w.ras','aeration.r'); p.register_stream('effluent','c.overflow')
    print('feed T',feedT, 'check:',p.check().summary()[:90].replace('\n',' '))
    for T in (288.15,279.15):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); s=p.steady_state(params=p.parameter_values({'aeration.T':T}))
        print('  aeration.T',T,'NH4 %.6f'%p.named_state(s.state)['aeration']['SNH'],[str(x.message)[:200] for x in w],flush=True)
go(None); go(288.15)
