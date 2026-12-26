import sys,pathlib,json,warnings,aquakin,traceback
from aquakin.study import check_study,load_study,study_results,list_studies
from aquakin import load_calibration
P=pathlib.Path(sys.argv[1])
for d in sorted((P/"studies").iterdir()):
    try:
        s=check_study(d); r=study_results(d); print(d.name,s.state,s.reasons,s.notes, "PRI",load_study(d).use_priors, "SUM",json.dumps({k:v for k,v in r.items() if k not in("index","files","notes","reasons","state","has_results","kind")},default=str)[:600])
        if r["kind"]=="calibrate":
            c=load_calibration(d/"results"); print("   load_cal",c.params if not hasattr(c,"std") else (getattr(c,"values",None),c.std))
    except Exception as e: print(d.name,"ERR"); traceback.print_exc(limit=-3)
