import sys,os,warnings,json
import numpy as np, jax.numpy as jnp, aquakin
OLD='pkg060' in aquakin.__file__
def case(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: r=f()
        except Exception as e: r=f'RAISED {type(e).__name__}: {str(e)[:300]}'
    print(f'[{f.__name__}]',str(r)[:700])
    for x in sorted({str(x.message)[:170] for x in w if x.category is not UserWarning or 'aquakin' in x.filename}): print('    warn:',x)
Y='''model: {name: my, version: "1.0", description: d}
species:
  - {name: S, units: gCOD/m3, default_concentration: 100.0, composition: {COD: 1.0, N: %s}, phase: soluble}
  - {name: X, units: gCOD/m3, default_concentration: 10.0, composition: {COD: 1.0, N: i_XB}, phase: particulate}
  - {name: SNH, units: gN/m3, default_concentration: 20.0, composition: {N: 1.0}, phase: soluble}
  - {name: SO, units: gO2/m3, default_concentration: 8.0, composition: {COD: -1.0}, phase: soluble}
conditions:
  - {name: T, units: K, default: 293.15}
parameters:
  Y: {value: 0.6, units: "-"}
  i_XB: {value: %s, units: "%s"}
  k: {value: 0.5, units: 1/d}
  K: {value: 10.0, units: g_COD/m3}
reactions:
  - name: growth
    rate: "k*[S]/(K+[S])*[X]"
    stoichiometry: {S: "-1/Y", X: 1, SNH: "-i_XB", SO: "-(1-Y)/Y"}
'''
@case
def param_units_gkg():
    open('work/m.yaml','w').write(Y%('0.0',86.0,'g_N/kg_COD'));m=aquakin.load_model_from_file('work/m.yaml');return m.composition()['X']
@case
def param_units_none():
    open('work/m.yaml','w').write((Y%('0.0',0.086,'x')).replace(', units: "x"',''));m=aquakin.load_model_from_file('work/m.yaml');return m.composition()['X']
@case
def small_fit():
    open('work/m.yaml','w').write(Y%('0.0',0.086,'g_N/g_COD'));m=aquakin.load_model_from_file('work/m.yaml')
    r=aquakin.BatchReactor(m,m.default_conditions());t=jnp.linspace(0.5,6,6);C0=m.default_concentrations()
    y=r.solve(C0,t_span=(0.,6.),t_eval=t).C_named('S')[:,None]+jnp.array([1,-1.5,.7,-.3,1.1,-.8])[:,None]
    c=aquakin.calibrate(r,C0,y,t,free_params=['k','K'],observed_species=['S'],sigma='estimate',loss='nll')
    return c.params_named,c.params_named_std
@case
def t_eval_outside():
    from aquakin.plant import Plant,CSTRUnit,InfluentSeries
    A=aquakin.load_model('asm1');p=Plant('p',time_unit='d');p.add_unit(CSTRUnit('a',A,volume=1.,input_port_names=['in'],conditions={'T':293.15}));p.add_influent('f',InfluentSeries.constant(A,Q=1.,SNH=1.),to='a.in')
    s=p.solve(t_span=(0.,1.),t_eval=jnp.array([0.,0.5,0.5,1.]));return s.t
@case
def reactor_undeclared():
    A=aquakin.load_model('asm1');c=A.default_conditions();aquakin.BatchReactor(A,{'T':293.15,'pH':7.0} );return 'ok'
@case
def ozone_user():
    m=aquakin.load_model('ozone_bromate');C=m.concentrations({'O3':1e-4,'Br-':1e-6},base='zeros') if 0 else m.default_concentrations()
    r=aquakin.BatchReactor(m,m.default_conditions());s=r.solve(C,t_span=(0.,600.));return float(s.C_named('BrO3-')[-1]),float(s.C_named('O3')[-1])
@case
def saved_fit_rt():
    f='work/fit_old'
    m=aquakin.load_model('ozone_bromate') if 0 else None
    import dataclasses
    return aquakin.load_calibration(f).params_named if os.path.exists(f) else None
@case
def signal_influent_csv():
    import pandas as pd
    A=aquakin.load_model('asm1');from aquakin.plant import read_influent_csv
    h=['t','SI','SS','XI','XS','XB_H','XB_A','XP','SO','SNO','SNH','SND','XND','SALK','Q']
    pd.DataFrame([[0.]+list(range(1,14))+[1000.],[1.]+list(range(1,14))+[1000.]],columns=h).to_csv('work/a.csv',index=False)
    o=[]
    for hh in (h,['time']+h[1:14]+['flow'],['t']+h[1:14]+['Q [m3/d]','note']):
        d=pd.read_csv('work/a.csv');
        if len(hh)==16: d['note']=1.0
        d.columns=hh; d.to_csv('work/b.csv',index=False)
        try: s=read_influent_csv('work/b.csv',A);o.append((float(s.Q[0]),float(s.C[0][A.species_index['SI']]),float(s.C[0][A.species_index['SNH']])))
        except Exception as e:o.append(str(e)[:160])
    return o
@case
def bod_ratio():
    from aquakin.plant import metrics
    return 'n/a'
