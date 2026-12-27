"""Shipped projects bsm1 and bsm2 run as studies from their files; saved plant opened again; numbers of every csv."""
import warnings; warnings.simplefilter('ignore')
import sys,shutil,csv,time,hashlib,json,numpy as np,aquakin; from pathlib import Path
from aquakin.study import *; import aquakin.study as st
from aquakin.study.templates import new_project
T=aquakin.__file__.split('/')[-3]; out={}
for t in ('bsm1','bsm2'):
    R=Path(f'sp_{T}/{t}'); shutil.rmtree(R,ignore_errors=True); R.parent.mkdir(exist_ok=True); new_project(R,t)
    for n in ('steady','dry_weather'):
        d=R/'studies'/n; s=time.time()
        if n=='dry_weather':
            y=(d/'study.yaml').read_text(); import yaml; z=yaml.safe_load(y); print(json.dumps(z,default=str)[:600]) if T=='lfg' else None
            tm=z['study'].get('time'); 
            if tm and 't_span' in tm: tm['t_span']=[0,.5]; tm['t_eval']=[0,.25,.5]; tm.pop('n_points',None); tm.pop('step',None)
            (d/'study.yaml').write_text(yaml.safe_dump(z))
        try: run_study(d); msg='ok'
        except Exception as e: msg=type(e).__name__+' '+str(e)[:250]
        print(T,t,n,msg,f'{time.time()-s:.0f}s',flush=True)
        for f in sorted((d/'results').rglob('*.csv')) if (d/'results').exists() else []:
            v=[]
            for r in csv.reader(open(f)):
                for x in r:
                    try: v.append(float(x))
                    except ValueError: pass
            out[f'{t}/{f.relative_to(R)}']=v
json.dump(out,open(f'stud_{T}.json','w'))
