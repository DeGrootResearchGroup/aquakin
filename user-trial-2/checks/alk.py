import warnings,aquakin,jax.numpy as jnp
from aquakin.plant import *
m=aquakin.load_model('asm1')
p=aquakin.Plant('p',time_unit='d')
p.add_unit(aquakin.CSTRUnit('t',m,volume=3000.,input_port_names=['f','r'],conditions={'T':288.15},aeration=aquakin.Aeration(do_setpoint=2.)))
p.add_unit(IdealClarifier('c',m,underflow_Q=4100.)); p.add_unit(SetpointSplitter('w',m,{'ras':4000.},remainder_port='was'))
p.connect('t','c');p.connect('c.underflow','w');p.connect('w.ras','t.r');p.effluent_endpoint='c.overflow';p.register_stream('effluent','c.overflow');p.register_stream('wastage','w.was')
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    p.add_influent('f',aquakin.characterize_influent(m,flow=4000.,total_cod=420.,tkn=45.,ammonia=32.,alkalinity=120.),to='t.f')
    print(p.check().summary()[:20]); s=p.steady_state(); sol=aquakin.PlantSolution(t=jnp.zeros(1),state=s.state[None,:],plant=p,params=p.default_parameters()); e=p.evaluate(sol)
n=p.named_state(s.state)['t']; print('conv',s.converged,'SALK',n['SALK'],'SNH',n['SNH'],'SNO',n['SNO'],e.notes,[str(x.message)[:200] for x in w])
