import re,shutil,sys,json,warnings,os,hashlib,subprocess
from pathlib import Path
import aquakin,aquakin.study as st
warnings.simplefilter('ignore'); T=Path('oldc'); shutil.rmtree(T,ignore_errors=True)
for g in ('g06','g06b'): shutil.copytree('../2116/'+g,T/g)
def t(n,f):
    try: r=re.sub(r'[+]g[0-9a-f]{8}','',json.dumps(f(),default=str)); print(n,'->',hashlib.md5(r.encode()).hexdigest()[:8],len(r))
    except Exception as e: print(n,'-> ERR',type(e).__name__,str(e).replace('\n',' ')[:260])
for f in sorted(T.glob('*/*/studies/*')):
    k=f.relative_to(T); t(f'{k} check',lambda:str(st.check_study(f))); t(f'{k} results',lambda:st.study_results(f)); t(f'{k} charts',lambda:st.study_charts(f)); t(f'{k} charts tank',lambda:st.study_charts(f,stream='tank',channels=['SNH','COD']))
    (f/'results/index.yaml').unlink(missing_ok=True); t(f'{k} results, index rebuilt',lambda:st.study_results(f))
rq=[('study_results',{'path':str((T/'g06b/asm1/studies/cal').resolve())}),('create_study',{'project':str((T/'g06b/asm1').resolve()),'name':'nw','study':dict(kind='calibrate',observables=[{'stream':'tank','channels':['SNH']}],free=['asm1.muH'],data='../cal/d.csv',sigma=0.5)}),('read_study',{'path':str((T/'g06b/asm1/studies/nw').resolve())}),('freeze_study',{'path':os.path.relpath(T/'g06b/asm1/studies/nw')}),('list_studies',{'project':'oldc/g06b/asm1'}),('copy_study',{'path':'oldc/g06b/asm1/studies/nw','name':'nw2'}),('rename_study',{'path':'oldc/g06b/asm1/studies/nw2','name':'nw3'}),('unfreeze_study',{'path':'oldc/g06b/asm1/studies/nw3','discard_results':True})]
p=subprocess.run([sys.executable,'-m','aquakin','serve'],input='\n'.join(json.dumps({'id':i,'command':c,**k}) for i,(c,k) in enumerate(rq))+'\n',capture_output=True,text=True)
for l in p.stdout.splitlines(): r=json.loads(l); print('worker',rq[r['id']][0],(json.dumps(r.get('result'))[:150] if r['ok'] else 'ERR '+r['error'][:300]))
