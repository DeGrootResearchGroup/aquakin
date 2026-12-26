import warnings,aquakin,numpy as np,jax.numpy as jnp
from aquakin.plant import *
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always'); m=aquakin.load_model_from_file('/opt/trial/users/07_simulator/asm1_iss.yaml'); print(len(w),'load warning(s)')
def go(**kw):
    p=aquakin.Plant('p',time_unit='d')
    p.add_unit(aquakin.CSTRUnit('t',m,volume=2000.,input_port_names=['f','r'],conditions={'T':293.15},aeration=aquakin.Aeration(do_setpoint=2.)))
    p.add_unit(TakacsClarifier('c',m,area=600.,height=4.,underflow_Q=1040.,**kw)); p.add_unit(SetpointSplitter('w',m,{'was':40.},remainder_port='ras'))
    p.add_influent('f',m.influent({'SS':80.,'XS':250.,'XI':60.,'SNH':25.,'SALK':7.,'XISS':60.},Q=1000.),to='t.f')
    p.connect('t','c');p.connect('c.underflow','w');p.connect('w.ras','t.r');p.effluent_endpoint='c.overflow';p.register_stream('effluent','c.overflow');p.register_stream('wastage','w.was')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); s=p.steady_state(); sol=aquakin.PlantSolution(t=jnp.zeros(1),state=s.state[None,:],plant=p,params=p.default_parameters()); e=p.evaluate(sol)
    n=p.named_state(s.state)['t']; cod=sum(n[k] for k in 'XI XS XB_H XB_A XP'.split())
    ef=p.stream(sol,'effluent'); g=lambda k:float(ef.C_named(k)[0]); 
    print('tank .75COD %.0f XISS %.0f | evaluate MLSS %.0f; eff .75COD %.2f XISS %.2f evaluate TSS %.2f'%(.75*cod,n['XISS'],e.sludge['MLSS'],.75*sum(g(k) for k in 'XI XS XB_H XB_A XP'.split()),g('XISS'),e.effluent['TSS']['mean']),e.notes,[str(x.message)[:200] for x in w])
    return p
p=go(); u=p.units['c']; print(u.tss_factors, u.particulate_species)
go(particulate_species=["XS","XI","XB_H","XB_A","XP","XND","XISS"],tss_factors=dict(XS=.75,XI=.75,XB_H=.75,XB_A=.75,XP=.75,XND=0.,XISS=1.))
