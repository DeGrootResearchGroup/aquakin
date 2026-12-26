import sys,shutil,json
from pathlib import Path
import aquakin,aquakin.study as st
src,dst=Path('g06b'),Path('g_read'); shutil.rmtree(dst,ignore_errors=True); shutil.copytree(src,dst)
from aquakin.study import query
for f in sorted(dst.glob('*/studies/*')):
    r=st.study_results(f); print(f.name,{k:(v if not isinstance(v,(dict,list)) else type(v).__name__) for k,v in r.items()})
f=dst/'asm1/studies/dyn'
print([n for n in dir(st) if not n.startswith('_')])
for what in ('streams','measured','stream:tank.out','stream:tank','states/tank'):
    try: print(what,str(st.read_results(f,what).get('columns'))[:100])
    except Exception as e: print(what,type(e).__name__,str(e)[:300])
