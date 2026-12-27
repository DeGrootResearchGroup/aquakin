exec(open("1966/pre.py").read()); from aquakin.study import *; from aquakin.study.templates import new_project; import json
D=pathlib.Path("1966/v6")
for n,w in (("noT",0),("T15",1)): W("0.6.0 file "+n,lambda:ssn(Plant.from_spec(D/f"{n}.yaml")),w,lambda r:r)
W("old template project flowsheet",lambda:ssn(Plant.from_spec(D/"proj/flowsheet.yaml")),0,lambda r:r)
N=pathlib.Path("1966/newproj"); shutil.rmtree(N,ignore_errors=True); new_project(str(N),"bsm1"); W("new template",lambda:ssn(Plant.from_spec(N/"flowsheet.yaml")),0,lambda r:r)
a,b=Plant.from_spec(D/"proj/flowsheet.yaml"),Plant.from_spec(N/"flowsheet.yaml"); y=a.initial_state()*1.1+.1; print("derivative identical",np.array_equal(a.derivative(y),b.derivative(y)))
for q in (D/"proj",N):
    for f in sorted((q/"studies").iterdir()):
        r,w,o=rec(lambda:run_study(f)); print(q.name,f.name,"ERR "+str(r)[:200] if isinstance(r,Exception) else check_study(f).state,len(w),o[:2])
import os; 
for f in sorted((D/"proj/studies").rglob("*.csv")): 
    g=N/f.relative_to(D/"proj"); print(f.name,"same" if g.exists() and g.read_bytes()==f.read_bytes() else "DIFFERS")
