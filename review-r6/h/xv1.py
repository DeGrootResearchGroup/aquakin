import sys,warnings,traceback,io,contextlib
import numpy as np, jax.numpy as jnp, aquakin
from aquakin.plant import *
import aquakin.plant as P
print('##',aquakin.__file__)
OUT='work/x_%s.csv'%('old' if 'pkg060' in aquakin.__file__ else 'new')
only=sys.argv[1:] 
def case(f):
    if only and f.__name__ not in only: return
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: r=f()
        except Exception as e: r=f'RAISED {type(e).__name__}: {str(e)[:330]}'
    print(f'[{f.__name__}]',r)
    for x in {str(x.message)[:200] for x in w if 'aquakin' in str(x.category) or issubclass(x.category,(UserWarning,FutureWarning,DeprecationWarning))}: print('    warn:',x)
A=aquakin.load_model('asm1')
FEED=dict(SS=60.0,SNH=30.0,XS=200.0,XI=50.,SALK=7.0)
def cstr(name='tank',V=1000.,tu='d',Q=500.,**kw):
    p=Plant('p',time_unit=tu); p.add_unit(CSTRUnit(name,A,volume=V,input_port_names=['in'],conditions={'T':293.15},**kw)); 
    p.add_influent('feed',InfluentSeries.constant(A,Q=Q,**FEED),to=f'{name}.in'); return p
f=lambda x:round(float(x),5)
@case
def mbr_default():
    p=Plant('m',time_unit='d'); p.add_unit(MBRUnit('mbr',A,volume=1000.,membrane_area=500.,waste_flow=50.,conditions={'T':293.15},aeration=Aeration(kla=240.)))
    p.add_influent('feed',InfluentSeries.constant(A,Q=1000.,**FEED),to='mbr.feed'); s=p.solve(t_span=(0.,30.))
    e=p.stream(s,'mbr.permeate'); return {k:f(e.C_named(k)[-1]) for k in('SNH','SNO','XB_H')}
@case
def sbr_default():
    ph=[SBRPhase("fill",.1,feed=True),SBRPhase("react",.3,kla=240.),SBRPhase("settle",.1,settle=True),SBRPhase("decant",.1,decant=True),SBRPhase("idle",.05)]
    sb=SBRUnit("sbr",A,ph,full_volume=1000.,feed_flow=5000.,decant_flow=5000.,settling=InterfaceSettling(v_settle=400.,area=200.),initial_fraction=.5,conditions={"T":293.15},feed="storage",storage_volume=600.)
    p=Plant('s',time_unit='d');p.add_unit(sb);p.add_influent('feed',InfluentSeries.constant(A,Q=769.,**FEED),to='sbr.feed')
    s=p.solve(t_span=(0.,.6),t_eval=jnp.array([0.,.55,.59]));e=p.stream(s,'sbr.effluent');return {k:f(e.C_named(k)[-2]) for k in('SNH','XB_H','XI')}
@case
def ifas_default():
    p=Plant('i',time_unit='d');p.add_unit(IFASUnit('t',A,input_port_names=['in'],biofilm_thickness=5e-4,volume=1000.,specific_surface_area=500.,fill_fraction=.4,conditions={'T':293.15},aeration=Aeration(kla=240.)))
    p.add_influent('feed',InfluentSeries.constant(A,Q=1000.,**FEED),to='t.in');s=p.solve(t_span=(0.,10.));return {k:f(p.stream(s,'t.out').C_named(k)[-1]) for k in('SNH','SNO')}
@case
def csv_columns():
    import pandas as pd
    p=cstr();s=p.solve(t_span=(0.,1.),t_eval=jnp.linspace(0,1,3))
    b=aquakin.BatchReactor(A,A.default_conditions()).solve(t_span=(0.,1.),t_eval=jnp.linspace(0,1,3))
    o=[]
    for x in (s.stream('tank.out'),b): x.to_csv(OUT);o.append(list(pd.read_csv(OUT).columns)[:4]+[pd.read_csv(OUT).shape]+[x.to_dataframe().index.name,list(x.to_dataframe().columns)[:3]+list(x.to_dataframe().columns)[-1:]])
    s.to_csv(OUT,unit='tank');o.append(list(pd.read_csv(OUT).columns)[:3])
    return o
@case
def pd_read_t():
    import pandas as pd
    s=cstr().solve(t_span=(0.,1.),t_eval=jnp.linspace(0,1,3)); s.stream('tank.out').to_csv(OUT); d=pd.read_csv(OUT);return d['t'].iloc[-1],d['Q'].iloc[-1]
@case
def influent_celsius(): return InfluentSeries.constant(A,Q=1.,T=15.0,**FEED).T
@case
def fan_out():
    p=cstr();p.add_unit(CSTRUnit('b',A,volume=10.,input_port_names=['in'],conditions={'T':293.15}));p.add_unit(CSTRUnit('c',A,volume=10.,input_port_names=['in'],conditions={'T':293.15}));p.connect('tank.out','b.in');p.connect('tank.out','c.in');return 'ok'
@case
def two_feeds_one_port():
    p=cstr();p.add_influent('feed2',InfluentSeries.constant(A,Q=500.,**FEED),to='tank.in');return 'ok'
@case
def extra_unit_condition():
    CSTRUnit('b',A,volume=10.,input_port_names=['in'],conditions={'T':293.15,'pH':7.});return 'ok'
@case
def inplace_influent():
    s=InfluentSeries.constant(A,Q=1.,**FEED); q=np.asarray(s.Q); 
    s.Q[:]=2.;return 'ok'
@case
def stream_other_params():
    p=cstr();s=p.solve(t_span=(0.,1.));q=p.default_parameters();q2=q.at[0].set(q[0]*1.1);return f(p.stream(s,'tank.out',params=q2).C_named('SNH')[-1])
@case
def solve_params_then_stream():
    p=cstr();q=p.default_parameters();q2=q.at[0].set(q[0]*1.1);s=p.solve(t_span=(0.,1.),params=q2);return p.stream(s,'tank.out').C_named('SNH')[-1], s.plant is p
@case
def hourly_do_loop():
    o=[]
    for tu,k in(('d',1.),('h',24.)):
        p=Plant('p',time_unit=tu);p.add_unit(CSTRUnit('tank',A,input_port_names=['in'],volume=1000.,conditions={'T':293.15},aeration=Aeration(do_setpoint=2.)));p.add_influent('feed',InfluentSeries.constant(A,Q=2000./k,XB_H=200.,**FEED),to='tank.in')
        s=p.solve(t_span=(0.,2.*k));o.append(f(s.final_named('tank',['SO'])['SO']))
    return o
@case
def composition_adm1():
    m=aquakin.load_model('adm1');t=aquakin.composition_table(m) if hasattr(aquakin,'composition_table') else m.composition();
    return t['X_pr'] if 'X_pr' in t else list(t)[:3],t.get('S_IN')
@case
def fn_ratio():
    m=aquakin.load_model('asm1');r=m.check_conservation(tol=0.01);return len(r)
@case
def niter():
    return 'n/a'
@case
def ss_criterion():
    p=cstr(aeration=Aeration(kla=240.));r=p.run_to_steady_state(tol=1e-2);return type(r).__name__,[f(x) for x in np.asarray(getattr(r,'state',r))[:4]],getattr(r,'converged',None)
@case
def sigma_mse():
    r=aquakin.BatchReactor(A,A.default_conditions());C0=A.default_concentrations();t=jnp.linspace(0,1,5);s=r.solve(C0,t_span=(0,1),t_eval=t)
    y=s.C_named('SNH')[:,None];c=aquakin.calibrate(r,C0,y*1.01,t,free_params=['muH'],observed_species=['SNH'],sigma=0.1,loss='mse');return c.params_named
@case
def aeration_attr(): return Aeration(do_setpoint=2.).kla_max
