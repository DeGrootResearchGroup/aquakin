import aquakin, pathlib, shutil, yaml, warnings
from aquakin.study import *
from aquakin.study import run_study, check_study, study_results, read_results
W=pathlib.Path(__file__).parent/"w3"; s=W/"studies/steady"
def t(n,f):
    try: print(n,"->",str(f())[:260])
    except Exception as e: print(n,"!!",type(e).__name__,str(e)[:420])
t("check",lambda:check_study(s))
t("results",lambda:study_results(s)["streams"]["effluent"]["SNH"])
t("rerun frozen",lambda:run_study(s,replace=True)); t("after",lambda:study_results(s)["streams"]["effluent"]["SNH"])
f=s/"snapshot/models/asm1.yaml"; o=f.read_text(); d=yaml.safe_load(o); print("snapshot conditions",d["conditions"])
d["conditions"][0]["units"]="K"; f.write_text(yaml.safe_dump(d,sort_keys=False)); t("check after adding units: K",lambda:check_study(s)); t("run after",lambda:run_study(s,replace=True)); f.write_text(o)
