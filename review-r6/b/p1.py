from common import *
from aquakin.study import run_study, study_results, read_results, check_study
from aquakin.mcp.charts import chart
def steady_two_obs():
    f=project("p1a")
    s={"kind":"simulate","observables":[{"stream":"effluent","channels":["SNH"]},{"stream":"effluent","channels":["COD","TN"]}]}
    d=study(f,"st",s); run_study(d); r=study_results(d); print(r["measured"], r["units"])
    print("streams", {k:v for k,v in r["streams"]["effluent"].items() if k in("SNH","Q","T")})
    d=study(f,"dy",{**s,"time":{"t_span":[0,1],"t_eval":[0,1]}}); run_study(d); print(read_results(d)["tables"]["measured"]["columns"])
def thinned():
    t=np.arange(0,60.0001,1/96); snh=np.full(t.size,10.0); 
    i=(t>=30.1)&(t<=30.15); snh[i]=3000.
    f=project("p1b",t,np.full(t.size,20000.),snh)
    d=study(f,"dy",{"kind":"simulate","streams":["effluent"],"time":{"t_span":[0,60],"t_eval":{"start":0,"stop":60,"num":5761}}})
    run_study(d)
    st=read_results(d,"streams",columns=["effluent.SNH"],stats=True)["stats"]; print(st)
    v=np.array(read_results(d,"streams",columns=["effluent.SNH"])["columns"]["effluent.SNH"])
    lim=st["effluent.SNH"]["max"]*.7
    print("true: rows",v.size,"max",v.max(),"above",(v>lim).sum(),"last",v[-1])
    p=chart(str(d),["effluent"],["SNH"],limit=lim); print(p.summary)
    from aquakin.plant.saved import load_results
    from aquakin.study.charts import study_charts
for fn in (steady_two_obs,thinned): probe(fn)
