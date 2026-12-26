import sys,os,warnings,json
import numpy as np, jax.numpy as jnp, aquakin
from aquakin.plant import *
OLD='pkg060' in aquakin.__file__; tag='old' if OLD else 'new'
A=aquakin.load_model('asm1')
FEED=dict(SS=60.0,SNH=30.0,XS=200.0,XI=50.,SALK=7.0)
def case(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: r=f()
        except Exception as e: r=f'RAISED {type(e).__name__}: {str(e)[:300]}'
    print(f'[{f.__name__}]',str(r)[:900])
    for x in sorted({str(x.message)[:200] for x in w if 'unclosed' not in str(x.message)}): print('    warn:',x)
def pl(T=None,**k):
    p=Plant('p',time_unit='d');p.add_unit(CSTRUnit('t',A,volume=1000.,input_port_names=['in'],conditions={'T':293.15},aeration=Aeration(kla=240.)));p.add_influent('feed',InfluentSeries.constant(A,Q=500.,**FEED,**({'T':T} if T else {})),to='t.in');return p
@case
def frames():
    p=pl(290.);s=p.solve(t_span=(0.,1.),t_eval=jnp.linspace(0,1,3));e=s.stream('t.out');d=e.to_dataframe();e.to_csv(f'work/e_{tag}.csv');s.to_csv(f'work/u_{tag}.csv',unit='t')
    r=aquakin.BatchReactor(A,A.default_conditions()).solve(A.default_concentrations(),t_span=(0.,1.),t_eval=jnp.linspace(0,1,3));r.to_csv(f'work/r_{tag}.csv')
    g=lambda x:open(f'work/{x}_{tag}.csv').readline().strip()[:60]+'...'+open(f'work/{x}_{tag}.csv').readline()[-0:0]
    return d.index.name,list(d.columns)[:2],list(d.columns)[-1],d.shape,g('e'),g('u'),g('r')
@case
def readback_old_csv():
    s=read_influent_csv('work/e_old.csv',A);return float(s.Q[0]),float(s.C[0][A.species_index['SNH']])
@case
def late_data_fit():
    p=pl();t=jnp.array([1.,1.5,2.,3.]);q=p.default_parameters();s=p.solve(t_span=(0.,3.),t_eval=t);y=p.stream(s,'t.out').C_named('SS')[:,None]
    c=p.calibrate(y,t,['asm1.muH'],y0=p.initial_state(),observed_endpoints=[('t.out',['SS'])]) if 0 else None
    import inspect
    return str(inspect.signature(p.calibrate))[:500]
@case
def sigma_per_time():
    r=aquakin.BatchReactor(A,A.default_conditions());C0=A.default_concentrations();t=jnp.linspace(.05,1,8);y=r.solve(C0,t_span=(0,1.),t_eval=t).C_named('SNH')+.3*jnp.array([1,-1,1,1,-1,-1,1,-1])
    c=aquakin.calibrate(r,C0,y,t,free_params=['muH'],observed_species=['SNH'],sigma=jnp.array([.1,.1,.1,.1,1,1,1,1.]),loss='nll',**({} if not OLD else {'priors':None}));return c.params_named,c.params_named_std
@case
def digester_gas_read():
    m=aquakin.load_model('adm1');p=Plant('adm',time_unit='d');p.add_unit(ADM1DigesterUnit('digester',m,volume=3400.));p.add_influent('feed',InfluentSeries.constant(m,Q=170.),to='digester.inlet')
    s=p.solve(t_span=(0.,5.));o={}
    for n,f in dict(stream=lambda:s.stream('digester.effluent').C_named('S_gas_ch4')[-1],unit=lambda:s.C_named('digester','S_gas_ch4')[-1],pstream=lambda:p.stream(s,'digester').C_named('S_gas_ch4')[-1]).items():
        try:o[n]=float(f())
        except Exception as e:o[n]=str(e)[:150]
    return o
@case
def set_attr_after():
    p=pl();s=p.solve(t_span=(0.,2.));a=float(s.final_named('t',['SNH'])['SNH']);p.units['t'].volume=400.;b=float(p.solve(t_span=(0.,2.)).final_named('t',['SNH'])['SNH']);return a,b
@case
def fractions():
    import aquakin as q
    c=aquakin.characterize_influent(A,Q=1000.,total_cod=400.,tkn=40.,**({}));return c.composition if hasattr(c,'composition') else c
