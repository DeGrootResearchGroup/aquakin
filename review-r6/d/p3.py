import aquakin,warnings,os
import numpy as np, jax, jax.numpy as jnp
import aquakin.plant as P
def T(name,f):
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); r=f()
        print(f'## {name}: {str(r)[:900]}', [str(x.category.__name__)+': '+str(x.message)[:260] for x in w] or '',flush=True)
    except Exception as e: print(f'## {name}: EXC {type(e).__name__}: {str(e)[:450]}',flush=True)
def load(rate,params='',extra='',conds='',species=None):
    y=f"""model: {{name: t, version: "1.0", description: d, references: []}}
species:
{species or '''  - {name: A, units: g/m3, default_concentration: 2.0}
  - {name: B, units: g/m3, default_concentration: 0.0}'''}
{conds}
parameters:
  k: {{value: 1.0, units: 1/d}}
{params}
reactions:
  - name: r1
    rate: "{rate}"
    stoichiometry: {{A: -1}}
{extra}
"""
    open('t.yaml','w').write(y); return aquakin.load_model_from_file('t.yaml')
def rate(expr,params='',C=(2.,0.),conds=None,cy=''):
    m=load(expr,params,conds=cy)
    c=m.default_conditions()
    if conds: c=c.with_(**conds)
    return float(-m.dCdt(jnp.array(C),m.default_parameters(),c.fields,0)[0])
T('lits 18446_000',lambda: rate("k*18446_000"))
T('trailing comma',lambda: rate("k*monod([A], 2.0,)"))
T('unary',lambda: rate("k*(-2**2)"))
T('caret',lambda: rate("k*2^2")); T('mod',lambda: rate("k*2%2"))
T('sqrt neg',lambda: rate("k*sqrt([B]-4)")); T('log0',lambda: rate("k*log([B])"))
T('safe_div',lambda: rate("k*safe_div([A],[B])"))
T('monod_ratio',lambda: (rate("k*monod_ratio([A],4,0.1)"),(2/4)/(0.1+2/4)))
T('monod_inh_ratio',lambda: (rate("k*monod_inh_ratio([A],4,0.1)"),0.1/(0.1+0.5)))
cy='conditions:\n  - {name: pH, units: "-", default: 7.0}\n  - {name: T, units: degC, default: 25.0}\n'
T('pHswitch',lambda: (rate("k*pH_switch(7.5)",cy=cy),1/(1+10**(-.5))))
T('pHinh', lambda:[rate("k*pH_inhibit(6,7)",cy=cy,conds={'pH':p}) for p in (5.,6.,6.5,7.,8.)])
T('pHinh bad', lambda: rate("k*pH_inhibit(7,6)",cy=cy))
T('arr degC',lambda:(rate("k*arrhenius(1.0,20000)",cy=cy),np.exp(-20000/8.314/298.15)))
T('T nounits',lambda: load("k*[A]",conds='conditions:\n  - {name: T, default: 293.15}\n'))
T('ref_T wrong',lambda: load("k2*[A]",params='  k2: {value: 1.0, units: 1/d, temperature: {theta: 1.05, ref_T: 20.0}}',conds='conditions:\n  - {name: T, units: K, default: 293.15}\n'))
th='  th: {value: 1.07}\n  k2: {value: 1.0, units: 1/d, temperature: {theta: th, ref_T: 293.15}}'
def ft():
    m=load("k2*[A]",params=th,conds='conditions:\n  - {name: T, units: K, default: 293.15}\n'); return m.summary()[-700:]
T('theta bounds',ft)
T('prior range',lambda: load("k2*[A]",params='  k2: {value: 0.67, units: 1/d, prior: {range: [0.6,0.75]}}').parameter_priors)
T('prior outside bounds',lambda: load("k2*[A]",params='  k2: {value: 0.67, units: 1/d, bounds: [0.6,0.7], prior: {mean: 0.9,std: 0.1}}'))
T('unknown key',lambda: load("k2*[A]",params='  k2: {value: 0.67, unit: 1/d}'))
T('dup key',lambda: load("k2*[A]",params='  k2: {value: 0.67}\n  k2: {value: 1}'))
T('species Q',lambda: load("k*[A]",species='  - {name: A}\n  - {name: Q}'))
T('defaults units',lambda: (load("k*[A]",species='  - {name: A}\n  - {name: B}').units_of('A')))
T('mixed time', lambda: load("k*[A]+k2*[A]",params='  k2: {value: 1, units: 1/h}').time_unit)
T('mixed check', lambda: load("k*[A]+k2*[A]",params='  k2: {value: 1, units: 1/h}').check_units())
T('dot name',lambda: load("k*[A]",params='  k.x: {value: 1, units: 1/h}'))
T('.nan',lambda: load("k*[A]",params='  kx: {value: .nan, units: 1/h}'))
T('shadow',lambda: load("k*[A]",extra='    parameters: {k: {value: 1}}'))
T('limiter warn',lambda: load("k*[A]",extra='positivity_limiter: {threshold: 5.0}'))
T('cond unknown',lambda: aquakin.BatchReactor(load("k*[A]"),aquakin.OperatingConditions(T=3.)))
# reactors
m=load("k*[A]")
r=aquakin.BatchReactor(m,m.default_conditions())
T('fd formula',lambda: aquakin.fit_dispersion)
E=aquakin.Event
T('event coincide',lambda:(lambda s:(np.array(s.C[:,1]),s.events_log))(r.solve(jnp.array([2.,0.]),t_span=(0.,2.),t_eval=jnp.array([0.5,1.,1.5,2.]),events=[E(at_times=[1.0],apply=lambda t,C,p:C.at[1].add(10.))])))
T('terminal',lambda:(lambda s:(np.array(s.t),np.array(s.C[:,0]),s.events_log))(r.solve(jnp.array([2.,0.]),t_span=(0.,2.),t_eval=jnp.array([0.5,1.,1.5,2.]),events=[E(cond_fn=lambda t,C,p:C[0]-1.0,terminal=True)])))
T('terminal none',lambda:(lambda s:(np.array(s.t),np.array(s.C[:,0]),s.events_log))(r.solve(jnp.array([2.,0.]),t_span=(0.,2.),events=[E(cond_fn=lambda t,C,p:C[0]-1.0,terminal=True)])))
T('hours',lambda:(lambda s:(np.array(s.t),s.events_log))(r.solve(jnp.array([2.,0.]),t_span=(0.,48.),time_unit='h',events=[E(at_times=[24.0],apply=lambda t,C,p:C.at[1].add(t))])))
a=aquakin.load_model('asm1')
T('biofilm warn',lambda: aquakin.BiofilmReactor(a,a.default_conditions(),n_layers=3,thickness=8e-4,area_per_volume=50.,diffusivity=1e-4,boundary_layer=1e-4))
T('forward_fast+persist',lambda:0)
T('persist+solver',lambda: aquakin.IntegratorConfig(persistent_newton=True,solver=__import__('diffrax').Kvaerno5()))
T('fluct std ranking',lambda: aquakin.sobol_indices_cost(17,1024))
# parameter names of units
def names(u,infl=None):
    pl=P.Plant('p',time_unit='d'); pl.add_unit(u); return [n for n in pl.parameter_names() if not n.startswith(('asm1.','adm1.'))]
ad=aquakin.load_model('adm1'); C={'T':293.15}
us={'ratio':lambda:P.RatioSplitter('u',a,{'o1':.5,'o2':.5}),'thr':lambda:P.ThresholdSplitter('u',a,threshold=100.),
'tak':lambda:P.TakacsClarifier('u',a,area=1500.,height=4.,underflow_Q=100.,size_parameters=True),
'prim':lambda:P.PrimaryClarifier('u',a,volume=900.,size_parameters=True),
'pi':lambda:P.PIController('u',a,'SO',2.,25.,.002,.001,120.,0.,360.,'s'),
'mbr':lambda:P.MBRUnit('u',a,volume=100.,size_parameters=True,**{}),
'dose':lambda:P.DosingUnit('u',a,flow=1.,reagent=P.Reagent(a,{'SS':4e5})),
'uv':lambda:P.UVUnit('u',a,volume=1.,intensity=10.,d10=5.,size_parameters=True),
'cct':lambda:P.ChlorineContactUnit('u',a,volume=1.,dose=5.,ct_per_log=1.,size_parameters=True),
'thick':lambda:P.IdealThickener('u',a,target_tss_percent=7.),
'dig':lambda:P.ADM1DigesterUnit('u',ad,volume=3400.,size_parameters=True),
'cstr':lambda:P.CSTRUnit('u',a,volume=10.,input_port_names=['in'],conditions=C,aeration=P.Aeration(do_setpoint=2.),size_parameters=True),
'ifas':lambda:P.IFASUnit('u',a,volume=500.,input_port_names=['in'],specific_surface_area=500.,fill_fraction=.5,biofilm_thickness=2e-4,conditions=C,size_parameters=True),
'delay':lambda:P.HydraulicDelayUnit('u',a,tau=.1),
'sensor':lambda:P.Sensor('u',model=a,measured='SO',signal_name='x',tau=.1)}
for k,f in us.items(): T('unit '+k,lambda f=f:names(f()))
import inspect
for k in ['MBRUnit','StorageTank','DosingUnit','Reagent','HydraulicDelayUnit','SBRPhase','SBRAeration','LayeredSettling']: T(k,lambda:inspect.signature(getattr(P,k)))
T('all',lambda:sorted(P.__all__))
