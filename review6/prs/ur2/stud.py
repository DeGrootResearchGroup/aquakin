import sys,shutil,os,json,tempfile
import aquakin
from aquakin.study import run_study
R=os.path.dirname(os.path.dirname(aquakin.__file__)); out={}
d=tempfile.mkdtemp(dir='.'); shutil.copytree(R+"/tests/fixtures/studies_0_6_0",d+"/p"); print(os.listdir(d+"/p"))
for n in ("evaluate","scenarios","rank","simulate_dynamic"):
    p=f"{d}/p/studies/{n}"
    shutil.rmtree(p+"/results",ignore_errors=True)
    try:
        run_study(p+"/study.yaml",replace=True)
        for r,_,fs in os.walk(p):
            for f in fs:
                if f.endswith((".csv",".json",".yaml")) and f!="study.yaml": out[n+"/"+os.path.relpath(os.path.join(r,f),p)]=open(os.path.join(r,f)).read()
        print(n,"ok",[k for k in out if k.startswith(n)])
    except Exception as e: print(n,type(e).__name__,str(e)[:300])
json.dump(out,open("stud_"+sys.argv[1]+".json","w")); shutil.rmtree(d)
