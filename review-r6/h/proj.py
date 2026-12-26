import glob,aquakin,warnings,json,sys
from aquakin.plant import *
R={}
for f in sorted(glob.glob('old/aquakin/projects/*/flowsheet.yaml')+glob.glob('old/examples/plantwide/**/flowsheet.yaml',recursive=True)):
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always');p=Plant.from_spec(f)
        for x in {str(x.message)[:250] for x in w}: print('  warn',f,x)
        s=p.steady_state()
        d={u+'.'+k:float(v) for u,z in p.named_state(s.state).items() for k,v in z.items()}
        R[f]={'x':d};print(f,'ok',s.converged,s.method if hasattr(s,'method') else '')
    except Exception as e: print(f,type(e).__name__,str(e)[:600]);R[f]=str(e)[:200]
json.dump(R,open('proj_%s.json'%('old' if 'pkg060' in aquakin.__file__ else 'new'),'w'))
