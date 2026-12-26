import aquakin, jax.numpy as jnp, numpy as np, warnings
import aquakin.plant as ap
A=aquakin; m=A.load_model('asm1')
def T(l,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: r=f()
        except Exception as e: r='!! '+type(e).__name__+': '+str(e)[:300]
    print(f'[{l}]',r)
    for x in w[:3]: print('   W',str(x.message)[:200])
feed=dict(SI=30.,SS=60.,XI=50.,XS=200.,XB_H=20.,SNH=30.,SND=6.,XND=10.,SALK=7.)
def plant(u,aer=None,sums=None):
    f={'d':1.,'h':1/24}[u]
    p=A.Plant('mine',time_unit=u)
    p.add_unit(A.CSTRUnit('t',m,volume=2000.,input_port_names=['feed','ras'],conditions={'T':288.15},aeration=aer or A.Aeration(kla=240*f)))
    p.add_unit(ap.IdealClarifier('c',m,underflow_Q=3080*f,capture_efficiency=.995))
    p.add_unit(ap.SetpointSplitter('s',m,{'ras':3000*f},remainder_port='was'))
    p.add_influent('feed',m.influent(feed,Q=3000.),to='t.feed')
    p.connect('t','c');p.connect('c.underflow','s');p.connect('s.ras','t.ras')
    p.register_stream('effluent','c.overflow');p.register_stream('wastage','s.was');p.register_stream('ras','s.ras')
    return p
def ev(p,**k):
    s=p.steady_state(); sol=A.PlantSolution(t=jnp.zeros(1),state=s.state[None],plant=p,params=p.default_parameters())
    return p.evaluate(sol,settings=A.EvaluationSettings(**k)),sol,s
def load(u):
    p=plant(u); q=p.steady_state()
    f={'d':1.,'h':1/24}[u]
    e,sol,s=ev(p,channels=['TSS','SNH'],limits=(A.Limit('effluent','TSS',20.,basis='load'),))
    x=p.stream(sol,'effluent'); hand=float(x.Q[0])/f*float(ap.derived_TSS(x.C,m)[0])/1000
    r=e.compliance[0]; return dict(hand_kg_d=hand,value=r.value,unit=r.unit,passed=r.passed,eff=e.effluent['TSS'],notes=e.notes,sludge=e.sludge,summary=str(e)[:200])
def dyn(u):
    f={'d':1.,'h':1/24}[u]; p=plant(u); n=1/f
    s0=p.steady_state().state
    sol=p.solve((0,3*n),t_eval=jnp.linspace(0,3*n,73),y0=s0) 
    e=p.evaluate(sol,settings=A.EvaluationSettings(limits=(A.Limit('effluent','TSS',20.,basis='load',period=n),)))
    r=e.compliance[0]; return r.value,r.unit,r.passed,r.periods
for u in 'dh': T('load '+u,lambda:load(u)); T('dyn '+u,lambda:dyn(u))
def aer(**k):
    p=plant('d',A.Aeration(**k)); c=p.check(); e,sol,s=ev(p); x=p.stream(sol,'effluent')
    return dict(conv=bool(s.converged),SNH=round(float(x.C_named('SNH')[0]),4),DO=round(float(x.C_named('SO')[0]),4),AE=round(e.energy['aeration'],1),check=str(c)[:150])
base=dict(kla=100.)
T('plain',lambda:aer(**base))
T('ref293',lambda:aer(**base,temperature_correction=True)); T('ref20',lambda:aer(**base,temperature_correction=True,ref_T=20.))
T('ref20 no corr',lambda:aer(**base,ref_T=20.))
T('ref20 bsm2',lambda:aer(**base,temperature_correction=True,ref_T=20.,saturation_model='bsm2')); T('ref293 bsm2',lambda:aer(**base,temperature_correction=True,saturation_model='bsm2'))
T('a.6',lambda:aer(**base,alpha=.6)); T('a60',lambda:aer(**base,alpha=60.)); T('b95',lambda:aer(**base,beta=95.)); T('b.95',lambda:aer(**base,beta=.95))
for x in (.6,60.): T(f'eff{x}',lambda:ev(plant('d'),aeration_system=A.AerationSystem(depth=4.5,blower_efficiency=x),cost_factors=A.CostFactors())[0].energy)
for b in (.7,70.):
    T(f'cl baf {b}',lambda:float(ap.ChlorineContactUnit('u',m,volume=100.,dose=2.,ct_per_log=15/1440,baffling_factor=b).log_removal(2.,5000.)))
    T(f'uv baf {b}',lambda:float(ap.UVUnit('u',m,volume=.05,intensity=10.,d10=10.,baffling_factor=b).log_inactivation(5000.)))
for k in ({},dict(uvt=50.),dict(uvt=50.,uvt_ref=70.)): T(f'uv {k}',lambda:float(ap.UVUnit('u',m,volume=.05,intensity=10.,d10=10.,**k).log_inactivation(5000.)))
def tank(fr):
    p=A.Plant('c',time_unit='d'); p.add_unit(ap.StorageTank('st',m,volume=100.,output_flow=10.,initial_fraction=fr)); p.add_influent('f',m.influent({'SNH':2.},Q=10.),to='st.in')
    c=str(p.check())[:120]; r=p.solve((0,5.),t_eval=jnp.linspace(0,5,3)); return np.asarray(r.state)[:,p.state_names()['st'].index('V')],c
T('tank .5',lambda:tank(.5));T('tank 50',lambda:tank(50.))
T('cmp',lambda:(lambda c:(c.inputs,c.outputs))(A.compare_scenarios(lambda x:x[0]*jnp.exp(-x[1]),{'base':{},'hi':{'k':.2}},input_names=['C0','k'])))
T('ghg',lambda:A.carbon_footprint(1000.,n2o_emission=1.,gwp_n2o=298.,gwp_ch4=25.))
