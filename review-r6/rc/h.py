import shutil, os, json, copy
from pathlib import Path
from trame.app import get_server
from aquakin_ui.app import Editor
from aquakin_ui.settings import Settings
from aquakin_ui import forms
from tests.ui.inprocess import InProcessWorker, InProcessRun
C=Path('/tmp/claude-0/s/454775769116/scratchpad/rc'); W=C/'work'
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
