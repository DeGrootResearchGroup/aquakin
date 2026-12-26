import warnings,aquakin,jax.numpy as jnp,sys
from aquakin.plant import *
name,comp,T=sys.argv[1],None,293.15
if name=='asm2d': comp=dict(SF=75.,SA=20.,SI=25.,XI=40.,XS=110.,XH=10.,SNH4=28.,SPO4=4.,SALK=.005); tk='XTSS'; ox='SO2'
else: comp=dict(SS=100.,SI=25.,XI=40.,XS=110.,XH=10.,SNH4=28.,SALK=.005); tk='XSS'; ox='SO2'
m=aquakin.load_model(name); 
if ox not in m.species: ox=[s for s in m.species if s.startswith('SO')][0]
comp={k if k in m.species else {'SNH4':'SNH'}.get(k,k):v for k,v in comp.items()}
for fill in (True,90.):
    c=dict(comp)
    C=m.concentrations(c,base='zero')
    if fill:
        from aquakin.plant import streams
        c[tk]=.75*(c['XI']+c['XS'])+.9*c['XH']+(90. if fill==90. else 0)
    p=aquakin.Plant('p',time_unit='d')
    p.add_unit(aquakin.CSTRUnit('t',m,volume=3000.,input_port_names=['f','r'],conditions={'T':T},aeration=aquakin.Aeration(do_setpoint=2.,species=ox)))
    p.add_unit(IdealClarifier('c',m,underflow_Q=4100.,particulate_species=[s for s in m.species if s[0]=='X'])); p.add_unit(SetpointSplitter('w',m,{'ras':4000.},remainder_port='was'))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); p.add_influent('f',m.influent(c,Q=4000.),to='t.f')
        p.connect('t','c');p.connect('c.underflow','w');p.connect('w.ras','t.r');p.effluent_endpoint='c.overflow';p.register_stream('effluent','c.overflow');p.register_stream('wastage','w.was')
        chk=p.check().summary()[:15]; s=p.steady_state(); sol=aquakin.PlantSolution(t=jnp.zeros(1),state=s.state[None,:],plant=p,params=p.default_parameters()); e=p.evaluate(sol,settings=aquakin.EvaluationSettings(limits=[aquakin.Limit('effluent','TSS',20.,basis='mean')]))
    print(name,'feed',tk,c.get(tk,0),'| conv',s.converged,'tank',tk,round(p.named_state(s.state)['t'][tk],1),'evaluate TSS',round(e.effluent['TSS']['mean'],2),'MLSS',round(e.sludge['MLSS'],1),'production',round(e.sludge['production'],1),chk,str(getattr(e,'compliance',None) or getattr(e,'limits',None))[:300],e.notes[:3],[str(x.message)[:120] for x in w],flush=True)
