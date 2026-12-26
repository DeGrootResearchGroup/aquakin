import sys,shutil,warnings,csv
from pathlib import Path
import aquakin
from aquakin.study import run_study,check_study
print(aquakin.__file__); src=Path(sys.argv[1]); dst=Path(sys.argv[2]); shutil.rmtree(dst,ignore_errors=True); shutil.copytree(src,dst)
for f in sorted(dst.glob('*/studies/*')):
    if len(sys.argv)>3 and sys.argv[3] not in str(f): continue
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: st=check_study(f).state
        except Exception as e: st='check '+type(e).__name__+str(e)[:200]
        try: run_study(f,replace=True); r='ok'
        except Exception as e: r=type(e).__name__+' '+str(e)[:420]
    print(f.relative_to(dst),'| before:',st,'|',r)
    for x in {str(x.message)[:300] for x in w}: print('    W',x)
    a=src/f.relative_to(dst)/'results'; b=f/'results'
    for p in sorted(b.rglob('*')):
        q=a/p.relative_to(b)
        if p.suffix in('.csv','.yaml') and q.exists() and p.name not in('index.yaml',):
            A,B=q.read_text().splitlines(),p.read_text().splitlines()
            d=[(x,y) for x,y in zip(A,B) if x!=y]
            if d or len(A)!=len(B): print('    DIFF',p.name,len(d),*[f'\n        {x[:150]}\n        {y[:150]}' for x,y in d[:3]])
