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
import csv
pr=tank('asm1',{'SS':70.,'XS':200.,'XB_H':30.,'SNH':30.,'SALK':7.},1000.,1000.)
ob=[{'stream':'tank','channels':['SNH','COD']}]
f=study(pr,'dyn',kind='simulate',streams=['tank'],time=T,observables=ob); go(f)
r=list(csv.reader(open(f/'results/measured.csv')))
def data(f): (f/'d.csv').write_text('t,tank.SNH,tank.COD\n'+'\n'.join(','.join(x) for x in r[1:])+'\n')
f=study(pr,'cal',kind='calibrate',observables=ob,free=['asm1.muH'],data='d.csv',sigma=0.5,use_priors=False,max_iter=20); data(f); go(f)
f=study(pr,'prof',kind='profile',observables=ob,free=['asm1.muH','asm1.bH'],profile='asm1.muH',grid=[5.,6.],data='d.csv',sigma=0.5,use_priors=False,max_iter=20); data(f); go(f)
go(study(pr,'post',kind='posterior',fit='cal',n_chains=2,n_draws=4,n_warmup=4))
go(study(pr,'eval',kind='evaluate',simulation='dyn'))
go(study(pr,'rank',kind='rank',free=['asm1.muH'],t_obs=[1.,2.],candidates=[{'name':'a','observables':ob,'sigma':0.5}]))
go(study(pr,'scen',kind='scenarios',time=T,streams=['tank'],scenarios={'a':{'asm1.muH':5.}}))
