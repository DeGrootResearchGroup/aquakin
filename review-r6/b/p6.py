from common import *
import time
from aquakin.study import *
from aquakin.study import run_study, study_results, read_results, study_form, create_study, study_mass_balance
from aquakin.mcp.charts import chart, compare
from aquakin_ui.study_form import study_from, draft_for
def thinned_year():
    t=np.arange(0,365.0001,1/96); snh=30*(1+.3*np.cos(2*np.pi*t)); snh[(t>=200.40)&(t<=200.50)]=300.
    f=project("p6",t,20000*(1+.3*np.sin(2*np.pi*t)),snh,V=2000.)
    d=study(f,"year",{"kind":"simulate","streams":["effluent"],"states":"none","time":{"t_span":[0,365],"t_eval":{"start":0,"stop":365,"num":35041}}})
    t0=time.time(); run_study(d); print("run",time.time()-t0)
    r=read_results(d,"streams",columns=["effluent.SNH"]); v=np.array(r["columns"]["effluent.SNH"]); tt=np.array(r["t"])
    print("true rows",v.size,"max",v.max(),"at",tt[v.argmax()],"last",v[-1],"above 100:",(v>100).sum(),"above 41:",(v>41).sum(),"of",v.size)
    print(chart(str(d),["effluent"],["SNH"],limit=100.).summary)
    print(chart(str(d),["effluent"],["SNH"],limit=41.).summary.splitlines()[-1])
    d2=study(f,"y2",{}); shutil.rmtree(d2); shutil.copytree(d,d2); print(compare([str(d),str(d2)],"effluent","SNH",limit=100.).summary.splitlines()[-1])
def forms():
    F=study_form(); dr=draft_for(F,"scenarios"); 
    dr["scenarios"]=[{"name":"winter","values":[{"name":"tank.T","value":"283.15"}]},{"name":"winter","values":[{"name":"asm1_local.muH","value":"3"}]}]
    print(study_from(F,"scenarios",dr))
    dr=draft_for(F,"simulate"); dr["parameters"]=[{"name":"a.x","value":"1"},{"name":"a.x","value":"2"}]; print(study_from(F,"simulate",dr))
    dr=draft_for(F,"scenarios"); dr["sweep"]=[{"name":"a.x","mode":"list","list":"1, 2"},{"name":"a.x","mode":"list","list":"3"}]; print(study_from(F,"scenarios",dr))
    dr=draft_for(F,"fisher"); dr["t_obs"]={"mode":"list","list":"0,5, 1,0"}; dr["sigma"]="0,1, 0,2"; print(study_from(F,"fisher",dr))
def hourclock():
    f=project("p6h"); s=yaml.safe_load((f/"flowsheet.yaml").read_text()); s["options"]={**(s.get("options") or {}),"time_unit":"h"}; s["units"]["feed"]["Q"]=2000/24; print({k:v for k,v in s["units"]["feed"].items() if k!="composition"},s["options"]); (f/"flowsheet.yaml").write_text(yaml.safe_dump(s,sort_keys=False))
    g=project("p6d")
    for tu in (None,"d","h"):
        T={"t_span":[0,48],"t_eval":[0,24,48],**({"time_unit":tu} if tu else {})}
        if tu=="d": T={"t_span":[0,2],"t_eval":[0,1,2],"time_unit":"d"}
        d=study(f,f"s_{tu}",{"kind":"simulate","streams":["effluent"],"time":T}); run_study(d); r=read_results(d,"streams",columns=["effluent.SNH","effluent.Q"],stats=True); print(tu,r["stats"]["effluent.SNH"]["final"],r["streams"],r["units"],r["time_unit"],study_mass_balance(d)["components"]["N"]["inflow"])
        e=study(f,f"e_{tu}",{"kind":"evaluate","simulation":f"s_{tu}"}); run_study(e); print(study_results(e)["evaluation"]["effluent"]["TN"],study_results(e)["evaluation"]["time_unit"])
    d=study(g,"s",{"kind":"simulate","streams":["effluent"],"time":{"t_span":[0,2],"t_eval":[0,1,2]}}); run_study(d); r=read_results(d,"streams",columns=["effluent.SNH"],stats=True);print("d-plant",r["stats"]["effluent.SNH"]["final"],r["streams"],study_mass_balance(d)["components"]["N"]["inflow"])
for fn in (forms,hourclock,thinned_year): probe(fn)
