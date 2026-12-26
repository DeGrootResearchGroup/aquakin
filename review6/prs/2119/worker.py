import json,subprocess,sys,os,shutil,yaml
from pathlib import Path
shutil.rmtree('wk',ignore_errors=True); shutil.copytree('../2116/g06b/asm1','wk'); shutil.rmtree('wk/studies'); os.chdir('wk'); os.umask(0o002)
os.chmod('flowsheet.yaml',0o664); Path('latin').mkdir(); Path('latin/flowsheet.yaml').write_bytes(Path('flowsheet.yaml').read_text().replace('name: asm1\n','name: "Débit"\n',1).encode('latin-1'))
sim=dict(kind='simulate',streams=['tank'],time={'t_span':[0,.5],'t_eval':[0,.25,.5]},influents={'feed':'../../feed.csv'}); Path('feed.csv').write_bytes('t,Q,SS,XS,XB_H,SNH,SALK\n0,1000,70,200,30,30,7\n1,1000,70,200,30,30,7\n'.encode('utf-8-sig'))
rq=[('create_study',dict(project='.',name='nw',study={k:v for k,v in sim.items() if k!='influents'})),('update_study',dict(path='studies/nw',study=sim)),('freeze_study',dict(path='studies/nw')),('copy_study',dict(path='studies/nw',name='nw2')),('rename_study',dict(path='studies/nw2',name='nw3')),('unfreeze_study',dict(path='studies/nw3')),('update_study',dict(path='studies/nw3',study={**sim,'integrator':{'dtmax':.1}})),('update_study',dict(path='studies/nw3',study={**sim,'description':'é'})),('list_studies',dict(project='.')),('read_spec',dict(path='latin/flowsheet.yaml')),('set_csv_style',dict(project='.',style='excel-comma-decimal')),('estimate_results',dict(path='studies/nw'))]
p=subprocess.run([sys.executable,'-m','aquakin','serve'],input='\n'.join(json.dumps({'id':i,'command':c,**k}) for i,(c,k) in enumerate(rq))+'\n',capture_output=True,text=True)
for l in p.stdout.splitlines(): r=json.loads(l); print('worker',rq[r['id']][0],(json.dumps(r.get('result'))[:150] if r['ok'] else 'ERR '+r['error'][:260]))
for s in ('nw','nw3'):
    q=subprocess.run([sys.executable,'-m','aquakin','study','run',f'studies/{s}'],capture_output=True,text=True); print('run',s,(q.stdout+q.stderr).strip().splitlines()[-1][:200])
print(Path('studies/nw/results/streams.csv').read_text()[:80] if Path('studies/nw/results').exists() else 'none')
print({str(x):oct(x.stat().st_mode&0o777) for x in [Path('studies/nw/study.yaml'),Path('studies/nw/frozen.yaml'),Path('studies/nw/results/streams.csv'),Path('aquakin.yaml'),Path('studies/nw/snapshot/flowsheet.yaml')] if x.exists()})
