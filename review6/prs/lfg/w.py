"""The editor's worker (aquakin serve) and its study process on the bsm1 project; a saved solution read back; a 55-state plant solved again from its spec file."""
from plants import *
import json,shutil,subprocess,yaml; from pathlib import Path
from aquakin_ui.worker import AquakinWorker
R=Path(f'w_{TREE}').resolve(); shutil.rmtree(R,ignore_errors=True); w=AquakinWorker(timeout=600)
def t(n,f):
    s=time.time()
    try: r=f(); print(TREE,n,str(r)[:230],f'{time.time()-s:.0f}s',flush=True); return r
    except Exception as e: print(TREE,n,'ERR',type(e).__name__,str(e)[:250],flush=True)
q=w.request
t('ping',lambda:q('ping')); t('catalog',lambda:len(q('catalog')['units'] if 'units' in q('catalog') else q('catalog')))
t('new_project',lambda:q('new_project',folder=str(R),template='bsm1')); f=str(R/'flowsheet.yaml')
sp=q('read_spec',path=f); sp=sp.get('spec',sp); t('check_spec',lambda:q('check_spec',spec=sp,base_dir=str(R)))
sp['units']; t('write_spec',lambda:q('write_spec',spec=sp,path=str(R/'copy.yaml'),base_dir=str(R)) and 'written')
t('list_studies',lambda:[(s['name'],s.get('state')) for s in q('list_studies',project=str(R))])
d=R/'studies'/'steady'
r=subprocess.run([sys.executable,'-m','aquakin','study','run','--json',str(d)],capture_output=True,text=True); print(TREE,'study run',r.returncode,r.stdout.strip().splitlines()[-1][:250] if r.stdout.strip() else r.stderr[-300:])
t('study_results',lambda:q('study_results',path=str(d))); t('state after',lambda:[(s['name'],s.get('state')) for s in q('list_studies',project=str(R))]); w.stop()
p,_,_=make('clarifier'); s=p.solve((0.,.5),t_eval=jnp.array([0.,.25,.5])); s.save(R/'sv'); L=aquakin.load_results(R/'sv'); print(TREE,'saved tables',str(L.index)[:120] if hasattr(L,'index') else L)
p.to_spec(R/'p.yaml'); s2=Plant.from_spec(R/'p.yaml').solve((0.,.5),t_eval=jnp.array([0.,.25,.5])); print(TREE,'from file, difference',float(jnp.max(jnp.abs(s2.state-s.state))),'sum',repr(float(s.state.sum())))
