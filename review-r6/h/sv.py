import aquakin,os,shutil,warnings,json,numpy as np,jax.numpy as jnp
from aquakin.plant import *
warnings.simplefilter('always')
OLD='pkg060' in aquakin.__file__
A=aquakin.load_model('asm1');F=dict(SS=60.0,SNH=30.0,XS=200.0,XI=50.,SALK=7.0)
if OLD:
    shutil.rmtree('work/svA',ignore_errors=True);shutil.rmtree('work/svD',ignore_errors=True);shutil.rmtree('work/cal',ignore_errors=True)
    p=Plant('p',time_unit='h');p.add_unit(CSTRUnit('t',A,volume=1000.,input_port_names=['in'],conditions={'T':293.15},aeration=Aeration(kla=10.)));p.add_influent('feed',InfluentSeries.constant(A,Q=20.,**F),to='t.in')
    s=p.solve(t_span=(0.,48.),t_eval=jnp.linspace(0,48,5));s.save('work/svA',streams=['t.out'],observables=[PlantObservable('t.out',['TSS','TKN','COD'])])
    m=aquakin.load_model('adm1');q=Plant('d',time_unit='d');q.add_unit(ADM1DigesterUnit('digester',m,volume=3400.));q.add_influent('feed',InfluentSeries.constant(m,Q=170.),to='digester.inlet')
    s=q.solve(t_span=(0.,2.),t_eval=jnp.linspace(0,2,3));s.save('work/svD',streams=['digester.effluent'],observables=[PlantObservable('digester.effluent',['COD','TKN','S_gas_ch4'])])
    r=aquakin.BatchReactor(A,A.default_conditions());C0=A.default_concentrations();t=jnp.linspace(.05,1,8);y=r.solve(C0,t_span=(0,1.),t_eval=t).C_named('SNH')[:,None]+.3*jnp.array([1,-1,1,1,-1,-1,1,-1])[:,None]
    c=aquakin.calibrate(r,C0,y,t,free_params=['muH'],observed_species=['SNH'],sigma='estimate',loss='nll',priors=None);c.save('work/cal')
for d in('work/svA','work/svD'):
    try:
        R=aquakin.load_results(d);print(d,R.tables,{k:list(v)[:4] if hasattr(v,'__iter__') else v for k,v in R.final_state.items()} if 0 else '')
        for tb in R.tables:
            try:
                x=R.read(tb);x=x if not hasattr(x,'columns') else x;print('  ',tb,type(x).__name__,str(x)[:260].replace('\n',' | '))
            except Exception as e:print('  ',tb,type(e).__name__,str(e)[:200])
    except Exception as e: print(d,type(e).__name__,str(e)[:300])
try: c=aquakin.load_calibration('work/cal');print(c.params_named,c.params_named_std,c.log_likelihood)
except Exception as e: print(type(e).__name__,str(e)[:300])
