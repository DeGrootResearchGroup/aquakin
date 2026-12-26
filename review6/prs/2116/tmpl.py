"""argv: make|rerun name folder [studies]. A template project of 0.6.0 run live, then rerun by another version."""
import sys,shutil,yaml,warnings,time
from pathlib import Path
import aquakin
from aquakin.study import new_project,run_study,check_study
print(aquakin.__file__); mode,name,folder=sys.argv[1:4]; F=Path(folder)
if mode=='make':
    shutil.rmtree(F,ignore_errors=True); new_project(F,name)
    p=F/'studies/dry_weather/study.yaml'; d=yaml.safe_load(p.read_text()); d['study']['time']={'t_span':[0,0.5],'t_eval':{'start':0,'stop':0.5,'num':11}}; p.write_text(yaml.safe_dump(d,sort_keys=False))
    e=F/'studies/ev'; e.mkdir(); (e/'study.yaml').write_text(yaml.safe_dump({'study':{'kind':'evaluate','simulation':'dry_weather','indices':True}}))
for s in ('steady','dry_weather','ev'):
    if len(sys.argv)>4 and s not in sys.argv[4:]: continue
    f=F/'studies'/s; t=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: print(s,'state',str(check_study(f))[:300])
        except Exception as x: print(s,'check',x)
        try: run_study(f,replace=True); print(s,'ok',round(time.time()-t))
        except Exception as x: print(s,type(x).__name__,str(x)[:500]); continue
        for m in {str(x.message)[:250] for x in w}: print('  W',m)
    for p in sorted((f/'results').iterdir()):
        if p.name in('streams.yaml','measured.yaml','evaluation.yaml'): print('  ',p.name); print('\n'.join(p.read_text().splitlines()[:(60 if p.name!='streams.yaml' else 24)]))
        if p.name=='measured.csv': L=p.read_text().splitlines(); print('  ',L[0]); print('  ',L[-1])
