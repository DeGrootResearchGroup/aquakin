from common import *
import json
from aquakin.plant.characterize import characterization_preview
from aquakin.study import *
from aquakin.study import read_results, run_study, study_results, study_mass_balance, check_study
m1=aquakin.load_model("asm1")
def char():
    for lab in ({"total_cod":400,"tkn":40,"ammonia":28,"filtered_cod":150,"flocculated_filtered_cod":180},{"total_cod":400,"tkn":40,"ammonia":28,"filtered_cod":450},{"total_cod":400,"tkn":25,"ammonia":28},{"total_cod":400,"tkn":29,"ammonia":28},{"total_cod":400,"tkn":40,"ammonia":28,"soluble_inert_cod":200}):
        try: r=characterization_preview(m1,lab,None); print(lab,{k:round(v["value"],2) for k,v in r["states"].items() if v["value"]},r["warnings"], sum(r["states"][k]["value"] for k in ("SI","SS","XI","XS","XB_H","XB_A","XP")))
        except Exception as e: print(lab,"ERR",str(e)[:300])
def reps():
    f=B/"work"/"cp"; R={"model":"../../models/dec.yaml"}; k=9e-4
    d=study(f,"reps",{"kind":"calibrate","reactor":R,"experiments":[{"data":"d.csv","initial":{"A":500.}},{"data":"e.csv","initial":{"A":100.}}],"observed":["A"],"free":["r.k1"],"sigma":5.,"laplace":True,"time_unit":"min"})
    (d/"d.csv").write_text("t,A\n10,300\n10,280\n30,100\n30,90\n60,20\n"); (d/"e.csv").write_text("t [h],A [mg/L]\n0.5,20\n1,4\n")
    run_study(d); q=study_results(d)["summary"]; print(q["fitted"],q["std"],q["n_observations"]); print(read_results(d,"data"),read_results(d,"fitted")["columns"])
    from scipy.optimize import minimize_scalar
    D=[(500,10,300),(500,10,280),(500,30,100),(500,30,90),(500,60,20),(100,30,20),(100,60,4)]; print("hand",minimize_scalar(lambda k:sum((a*np.exp(-k*60*t)-y)**2 for a,t,y in D),bounds=(5e-4,2e-3),method="bounded",options={"xatol":1e-10}).x)
    (d/"d.csv").write_text("t,A\n30,100\n10,300\n60,20\n")
    try: run_study(d,replace=True); print("unsorted",study_results(d)["summary"]["fitted"])
    except Exception as e: print("unsorted ERR",str(e)[:200])
def plantdata():
    f=B/"work"/"dk"; K=["decay.r.k1"]; OBS=[{"stream":"eff","channels":["A","B"]}]
    base={"kind":"calibrate","free":K,"observables":OBS,"sigma":[2e-5,1e-5],"data":"d.csv","laplace":True}
    txt=(f/"studies/c_plain/d.csv").read_text().splitlines()
    for n,rows in (("ok",txt),("unsorted",[txt[0],txt[3],txt[1],txt[2],*txt[4:]]),("dup",[*txt[:3],txt[2],*txt[3:]]),("blank",[txt[0],txt[1].rsplit(",",1)[0]+",nan",*txt[2:]]),("empty",[txt[0],txt[1].rsplit(",",1)[0]+",",*txt[2:]]),("bom",["\ufeff"+txt[0],*txt[1:]]),("t0",[txt[0],"0,0,0",*txt[1:]])):
        d=study(f,"pd_"+n,base); (d/"d.csv").write_text("\n".join(rows)+"\n",encoding="utf-8")
        try: run_study(d); q=study_results(d)["summary"]; print(n,q["fitted"],q["std"],q["n_observations"])
        except Exception as e: print(n,"ERR",type(e).__name__,str(e)[:250])
def init():
    f=B/"work"/"dk"
    from aquakin.utils.result_files import write_named_values
    for n,st in (("full",{"tank":{"A":1e-3,"B":2e-4}}),("part",{"tank":{"A":1e-3}}),("extra",{"tank":{"A":1e-3,"B":0.,"C":1.}}),("unit",{"tnk":{"A":1e-3,"B":0.}})):
        d=study(f,"in_"+n,{"kind":"simulate","streams":["eff"],"initial_state":"y.yaml","time":{"t_span":[12,24],"t_eval":[12,18,24]}}); write_named_values(d/"y.yaml",st)
        try: run_study(d); print(n,read_results(d,"streams",columns=["eff.A","eff.B"])["columns"])
        except Exception as e: print(n,"ERR",type(e).__name__,str(e)[:250])
for fn in (char,reps,plantdata,init): probe(fn)
