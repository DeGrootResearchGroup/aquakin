"""write: hourly and daily project with simulate, evaluate (states saved and not), scenarios; run. read: reopen a project another tree wrote."""
from common4 import *; import shutil,yaml,csv,json; from pathlib import Path
from aquakin.study import run_study,check_study,study_charts
mode,src=sys.argv[1:3]
def dump(R):
    for f in sorted((R/'studies').rglob('*')):
        if f.suffix=='.csv' and f.name in('compliance.csv','summary.csv','kpis.csv','scenarios.csv','comparison.csv') : print('  ',f.relative_to(R),f.read_text().strip().replace('\n',' || ')[:700])
        if f.name=='evaluation.yaml': z=yaml.safe_load(f.read_text()); print('  ',f.relative_to(R),json.dumps(z.get('effluent'))[:330],[n for n in z.get('notes',[]) if 'limit' in n],json.dumps(z.get('figures') or z.get('values') or '')[:200])
        if f.name=='statistics.yaml': z=yaml.safe_load(f.read_text()); print('  ',f.relative_to(R),{t:{g:(x['load'].get('A'),x.get('load_units',{}).get('A')) for g,x in v.get('streams',{}).items()} for t,v in z['tables'].items() if v.get('streams')})
model('g/m3')
if mode=='write':
    for c in ('h','d'):
        k=PER[c]; R=Path(f'pj_{TREE}_{c}'); shutil.rmtree(R,ignore_errors=True); R.mkdir(); shutil.copytree('tmp',R/'models',ignore=lambda d,n:[x for x in n if not x.startswith(f'{TREE}_g_m3kg')]) 
        f=next((R/'models').glob('*.yaml')); mm=aquakin.load_model_from_file(str(f.resolve())); plant(mm,c).to_spec(R/'flowsheet.yaml')
        lim=[dict(stream='effluent',channel='A',max=140.,basis='load',period=2*k),dict(stream='effluent',channel='COD',max=600.,basis='load')]
        T=dict(time={'t_span':[0,4*k],'t_eval':[float(x) for x in TD*k]},streams=['effluent'])
        S_={'sim':dict(kind='simulate',**T),'simn':dict(kind='simulate',states='none',**T),'ev':dict(kind='evaluate',simulation='sim',channels=['A','COD'],limits=lim),'evn':dict(kind='evaluate',simulation='simn',channels=['A','COD'],limits=lim),'sc':dict(kind='scenarios',scenarios={'b':{},'big':{'tiny.r1.k':1.}},channels=['A','COD'],limits=lim,**T)}
        for n,q in S_.items():
            d=R/'studies'/n; d.mkdir(parents=True); (d/'study.yaml').write_text(yaml.safe_dump({'study':q}))
            try: run_study(d); print(TREE,c,n,'ran')
            except Exception as e: print(TREE,c,n,'ERR',type(e).__name__,str(e)[:300])
        dump(R)
else:
    R=Path(f'pj_{src}_h_copy'); shutil.rmtree(R,ignore_errors=True); shutil.copytree(f'pj_{src}_h',R); 
    for n in ('sim','ev','evn','sc'):
        z=check_study(R/'studies'/n); print(TREE,'reopened',n,z.state,z.reasons,getattr(z,'notes',''),getattr(z,'warnings',''))
    L=aquakin.load_results(R/'studies/sim/results'); r=L.read('streams',stats=True); print('  stats read',str(r.get('streams') if isinstance(r,dict) else r)[:400])
    try: print('  subset',str(L.read('streams',columns=['effluent.A','effluent.Q'],stats=True))[-300:])
    except Exception as e: print('  subset ERR',str(e)[:200])
    run_study(R/'studies/ev',replace=True); print(' rerun of ev only'); dump(R)
