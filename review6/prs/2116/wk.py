import json,subprocess,sys,shutil,os
shutil.rmtree('g_wk',ignore_errors=True); shutil.copytree('g06b','g_wk'); W=os.path.abspath('g_wk/asm1')
A=W+'/studies/'
spec=None
rq=[('ping',{}),('list_studies',{'project':W}),('read_study',{'path':A+'dyn'}),('study_results',{'path':A+'dyn'}),('read_results',{'path':A+'dyn','table':'streams'}),
('read_results',{'path':A+'dyn','table':'stream:tank.out'}),('study_mass_balance',{'path':A+'dyn'}),('study_balance',{'path':A+'dyn'}),('study_charts',{'path':A+'dyn'}),('estimate_results',{'path':A+'dyn'}),('estimate_results',{'path':A+'scen'}),
('read_spec',{'path':A+'dyn/snapshot/flowsheet.yaml'}),('check_model',{'path':A+'dyn/snapshot/models/asm1.yaml'}),
('study_results',{'path':A+'post'}),('update_study',{'path':A+'dyn','study':None}),('copy_study',{'path':A+'dyn','name':'dyn2'}),('rename_study',{'path':A+'dyn2','name':'dyn3'}),
('unfreeze_study',{'path':A+'dyn3'}),('unfreeze_study',{'path':A+'dyn3','discard_results':True}),('estimate_results',{'path':A+'dyn3'}),('freeze_study',{'path':A+'dyn3'}),('estimate_results',{'path':A+'dyn3'})]
p=subprocess.run([sys.executable,'-m','aquakin','serve'],input='\n'.join(json.dumps({'id':i,'command':c,**k}) for i,(c,k) in enumerate(rq))+'\n',capture_output=True,text=True)
for l in p.stdout.splitlines():
    try: r=json.loads(l)
    except Exception: print('??',l[:200]); continue
    i=r.get('id'); s=json.dumps(r.get('result')) if r.get('ok') else 'ERR '+str(r.get('type'))+': '+r['error']
    print(rq[i][0] if isinstance(i,int) else i, os.path.basename(rq[i][1].get('path','')) if isinstance(i,int) else '', s[:430])
print(p.stderr[-600:])
