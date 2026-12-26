import sys,warnings,aquakin; warnings.simplefilter("ignore")
from aquakin.study import *; from aquakin.study.study import load_study
import json
def show(n):
    r=study_results("studies/"+n)["summary"]; print(aquakin.__file__[-30:],n,check_study("studies/"+n).state,{k:(round(v["optimum"],4),round(v["mean"],4)) for k,v in r["parameters"].items()} if "parameters" in r else (r["fitted"],r.get("priors")))
if sys.argv[1]=="old":
    for n in("rcal","rpost","cal","post"): run_study("studies/"+n,replace=True); show(n)
    freeze_study("studies/rpost"); freeze_study("studies/post"); freeze_study("studies/rcal"); freeze_study("studies/cal")
else:
    for n in("rpost","post","rcal","cal"):
        show(n)
        try: run_study("studies/"+n,replace=True); show(n)
        except Exception as e: print(n,"ERR",repr(e)[:300])
