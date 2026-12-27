import json,subprocess,sys,os,shutil,tempfile
P=sys.argv[1]; S="/tmp/claude-0/s/258095737608/scratchpad"
src=open(f"{P}/aquakin_ui/worker.py").read()
sys.path.insert(0,P)
from aquakin_ui.worker import AquakinWorker
import inspect
w=AquakinWorker(); d=tempfile.mkdtemp()+"/x"
def r(c,**k):
    try: a=w.request(c,**k); print(c,json.dumps(a,sort_keys=True,default=str)[:100000].replace(d,"D"))
    except Exception as e: print(c,type(e).__name__,str(e)[:300].replace(d,"D"))
import threading
r("ping"); r("project_templates")
for t in ("bsm1","bsm2"):
    e=d+t; r("new_project",folder=e,template=t); f=e+"/flowsheet.yaml"; sp=w.request("read_spec",path=f)
    for c in ("check_spec","fingerprint","plant_choices","simulation_study","spec_text"): r(c,spec=sp,base_dir=e)
    r("list_studies",project=e)
    if t=="bsm1":
        g=w.request("create_study",project=e,name="mine",study={"kind":"simulate","time":{"t_span":[0,1],"t_eval":{"start":0,"stop":1,"num":5}},"streams":["effluent"]})
        r("estimate_results",path=g)
        rd,wr=os.pipe(); x=subprocess.run([sys.executable,"-m","aquakin","study","run","--json",g],stdin=rd,capture_output=True,text=True); os.close(wr); print(x.returncode,x.stdout[-300:],x.stderr[-600:])
        r("study_results",path=g); r("read_results",path=g,table="streams"); r("study_charts",path=g,stream="effluent",channels=["SNH"])
        for l in sorted(os.listdir(g+"/results")): 
            if l.endswith((".csv",)): print(l,open(g+"/results/"+l).read()[:300])
r("catalog"); r("study_form"); r("check_unit",kind="tank",name="x",settings={"volume":10.}); w.stop()
