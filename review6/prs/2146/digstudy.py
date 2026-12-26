import warnings; warnings.simplefilter("ignore")
import sys,yaml,pathlib,shutil,csv; sys.path.insert(0,"2146"); src=open("2146/dig.py").read().split("R={n:fig")[0]; exec(src)
from aquakin.study import *
w=pathlib.Path(sys.argv[1]).absolute(); shutil.rmtree(w,ignore_errors=True)
for o in ("A","B","AB"):
    d=w/o; d.mkdir(parents=True); p,_=plant(list(o)); p.to_spec(d/"flowsheet.yaml"); L=[{"stream":"effluent","channel":"SNH","max":40.}]; T={"t_span":[0,1],"t_eval":{"start":0,"stop":1,"num":5}}
    for n,st in (("sim",{"kind":"simulate","time":T,"streams":["effluent"]}),("ev",{"kind":"evaluate","simulation":"sim","limits":L}),("sc",{"kind":"scenarios","time":T,"streams":["effluent"],"limits":L,"scenarios":{"base":{},"warmA":{f"{o[0]}.T":313.15}}})):
        f=d/"studies"/n; f.mkdir(parents=True); (f/"study.yaml").write_text(yaml.safe_dump({"study":st}))
        try:
            run_study(f)
            if n=="ev": e=yaml.safe_load((f/"results/evaluation.yaml").read_text()); print(o,n,e["digester"],e["energy"]["mixing"],[x for x in e["notes"] if "digest" in x])
            if n=="sc": print(o,n,[(r["scenario"],r.get("digester.methane"),r.get("digester.heating"),r.get("energy.mixing")) for r in csv.DictReader(open(f/"results/comparison.csv"))])
        except Exception as e: print(o,n,type(e).__name__,str(e)[:300])
    print(o,[ (s["name"],s["state"]) if isinstance(s,dict) and "name" in s else str(s)[:60] for s in list_studies(d)])
