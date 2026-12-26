import shutil, os, json, copy
from pathlib import Path
from trame.app import get_server
from aquakin_ui.app import Editor
from aquakin_ui.settings import Settings
from aquakin_ui import forms
from tests.ui.inprocess import InProcessWorker, InProcessRun
C=Path('/tmp/claude-0/s/454775769116/scratchpad/c2'); W=C/'work'
_n=[0]; _w=InProcessWorker()
def project(src='bsm1',name=None):
    _n[0]+=1; d=W/(name or f'p{os.getpid()}_{_n[0]}'); shutil.rmtree(d,ignore_errors=True)
    shutil.copytree(f'/home/user/aquakin/aquakin/projects/{src}',d); return d
def ed(path=None):
    _n[0]+=1
    return Editor(get_server(name=f's{_n[0]}',client_type='vue3'),worker=_w,path=path,settings=Settings(C/'ui.json') if False else Settings(), start_run=InProcessRun)
def sel(e,u): e.on_select({'nodes':[u],'edges':[]})
def rows(e): return json.loads(json.dumps(e.state.sel_rows))
def setr(e,**kv):
    r=rows(e)
    for k,v in kv.items():
        k=k.replace('__','.'); hit=[x for x in r if x['key']==k]; assert hit,(k,[x['key'] for x in r]); hit[0]['value']=v
    return r
def show(e): return {r['key']:r['value'] for r in rows(e)}
import yaml, traceback, time, warnings
TPL=Path('/tmp/claude-0/s/454775769116/scratchpad/c/tpl')
def T(f):
    print('=====',f.__name__,flush=True); t=time.time()
    try: f()
    except Exception: traceback.print_exc(limit=6)
    print('   [%.1fs]'%(time.time()-t),flush=True)
def tank(n):
    d=W/n; shutil.rmtree(d,ignore_errors=True); shutil.copytree(TPL/'tank',d); return d
def ap(e,u,**kv):
    sel(e,u); e.state.message=''; e.apply_form(setr(e,**kv)); return e.state.sel_errors or None
def chk(e):
    p=e._check_plant(); return p.get('error'),p.get('warnings'),p.get('unit_issues')
def setsp(e,**kv):  # species table
    r=rows(e); t=[x for x in r if x['key']=='composition'][0]['value']
    for k,v in kv.items():
        h=[x for x in t if x['species']==k]
        if h: h[0]['value']=v
        else: t.append({'species':k,'value':v})
    e.apply_form(r)
