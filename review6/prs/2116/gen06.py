"""Run with 0.6.0: small projects, each study frozen and run."""
import sys,shutil,yaml,warnings,numpy as np
from pathlib import Path
import aquakin; assert 'v060' in aquakin.__file__
from aquakin.plant import Plant,CSTRUnit
from aquakin.study import freeze_study,run_study
root=Path(sys.argv[1]); shutil.rmtree(root,ignore_errors=True); root.mkdir()
def tank(name,feed,V,Q,own=None):
    pr=root/name; pr.mkdir()
    if own: (pr/'models').mkdir(); (pr/'models/own.yaml').write_text(own); m=aquakin.load_model_from_file(pr/'models/own.yaml')
    else: m=aquakin.load_model(name)
    p=Plant(name)
    p.add_unit(CSTRUnit('tank',m,volume=V,input_port_names=['inlet'],conditions=dict(m.condition_defaults())))
    p.add_influent('feed',m.influent(feed,Q=Q),to='tank')
    p.to_spec(pr/'flowsheet.yaml'); return pr
def study(pr,name,**s):
    f=pr/'studies'/name; f.mkdir(parents=True); (f/'study.yaml').write_text(yaml.safe_dump({'study':s},sort_keys=False)); return f
def go(f):
    try: freeze_study(f); run_study(f); print(f.relative_to(root),'ok',flush=True)
    except Exception as e: print(f.relative_to(root),type(e).__name__,str(e)[:400],flush=True)
T={'t_span':[0,2],'t_eval':[0,1,2]}
ch=['COD','TSS','TKN','NOx','TN']
pr=tank('adm1',{'X_ch':5.,'X_pr':5.,'X_li':2.,'S_IN':0.01,'S_IC':0.05,'S_ch4':0.02},100.,5.)
go(study(pr,'dyn',kind='simulate',streams=['tank'],time=T,observables=[{'stream':'tank','channels':['COD','TKN','TN']}]))
go(study(pr,'steady',kind='simulate',streams=['tank'],observables=[{'stream':'tank','channels':['COD','TKN','TN']}]))
go(study(pr,'fisher',kind='fisher',observables=[{'stream':'tank','channels':['COD']}],free=['adm1.k_hyd_ch'],t_obs=[0.5,1,2],sigma=0.1))
0 and go(study(pr,'scen',kind='scenarios',time=T,streams=['tank'],scenarios={'a':{'adm1.k_hyd_ch':5.}},observables=[{'stream':'tank','channels':['COD']}]))
f=study(pr,'cal',kind='calibrate',observables=[{'stream':'tank','channels':['COD']}],free=['adm1.k_hyd_ch'],data='d.csv',sigma=0.05)
import csv
r=list(csv.reader(open(pr/'studies/dyn/results/observables.csv'))) if (pr/'studies/dyn/results/observables.csv').exists() else None
print(r[:3] if r else [x.name for x in (pr/'studies/dyn/results').rglob('*')])
if r:
    j=[i for i,h in enumerate(r[0]) if 'COD' in h][0]
    (f/'d.csv').write_text('t,tank.COD\n'+'\n'.join(f'{x[0]},{x[j]}' for x in r[2 if not r[1][0].replace(".","").replace("e","").isdigit() else 1:])+'\n'); go(f)
pr=tank('asm2d',{'SF':30.,'SNH4':16.,'XS':125.,'XTSS':180.,'SPO4':3.6,'SALK':5.},1000.,1000.)
go(study(pr,'dyn',kind='simulate',streams=['tank'],time=T,observables=[{'stream':'tank','channels':ch}]))
pr=root/'reactors'; pr.mkdir(); (pr/'flowsheet.yaml').write_text((root/'adm1/flowsheet.yaml').read_text())
def rx(name,model,obs,free,init,t,sig=0.01,kind='fisher',**k):
    f=study(pr,name,kind=kind,reactor=dict(model=model,conditions={}),observed=obs,free=free,t_obs=t,sigma=sig,experiments=[{'initial':init}],**k); go(f)
rx('ozone','ozone_bromate',['O3'],['O3_Br_direct.k1'],{},[10.,60.])
rx('uv','uv_h2o2',['target','H2O2'],['OH_target.k_OH_target'],{},[60.,300.],1e-8)
rx('uvdesign','uv_h2o2',['target'],['OH_target.k_OH_target'],{},[60.,300.],1e-8,'design',time_bounds=[1.,600.])
