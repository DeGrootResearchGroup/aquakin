import sys,json,os,re; P=sys.argv[1]; sys.path.insert(0,P)
from aquakin_ui.worker import AquakinWorker
w=AquakinWorker()
def r(c,**k):
    try: a=json.dumps(w.request(c,**k),default=str); print(c,len(a),"hold at:",a.count("hold at 15"),a[:350] if c=="check_spec" else "")
    except Exception as e: print(c,type(e).__name__,str(e)[:200])
for d in ("1966/newproj","1966/v6/proj","1966/proj"):
    d=os.path.abspath(d); print("--",d.split("/")[-1]); sp=w.request("read_spec",path=d+"/flowsheet.yaml"); r("check_spec",spec=sp,base_dir=d); r("list_studies",project=d); st=sorted(os.listdir(d+"/studies")); r("study_results",path=d+"/studies/"+("sim" if "sim" in st else st[0]))
w.stop()
