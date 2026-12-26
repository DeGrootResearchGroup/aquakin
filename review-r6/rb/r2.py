import sys; sys.path.insert(0,"/tmp/claude-0/s/454775769116/scratchpad/b")
import common; from pathlib import Path; common.B=Path(__file__).parent
from common import *
from aquakin.study import run_study, study_results, read_results, check_study, study_charts
from aquakin.study.charts import chart_specs
from aquakin.mcp.charts import chart, compare
from aquakin.mcp.projects import query_results, preview_table, study_status
from aquakin.mcp import projects as mp
from aquakin.plant.performance import EvaluationSettings, Limit
t=np.arange(0,31.0001,1/96); snh=30*(1+.3*np.cos(2*np.pi*t)); snh[(t>=20.26)&(t<=20.27)]=3000.
def long():
    f=project("long",t,np.full(t.size,20000.),snh,V=500.)
    d=study(f,"m",{"kind":"simulate","streams":["effluent"],"states":"none","time":{"t_span":[0,31],"t_eval":{"start":0,"stop":31,"num":2977}}}); run_study(d)
    v=np.array(read_results(d,"streams",columns=["effluent.SNH"])["columns"]["effluent.SNH"]); st=read_results(d,"streams",columns=["effluent.SNH"],stats=True)["stats"]["effluent.SNH"]
    print("rows",v.size,"max",v.max(),"last",v[-1],"n>45",(v>45).sum(),"max of even rows",v[::2].max(),"odd",v[1::2].max()); print(st["max"],st["final"])
    print(chart(str(d),["effluent"],["SNH"],limit=45.).summary)
    print("editor", len(study_charts(d,"effluent",["SNH"])), max(p[1] for p in chart_specs(d,"effluent",["SNH"])[0][1].series[0].points))
def shortp():
    global F,tt
    tt=np.arange(0,2.0001,1/24); Q=20000*(1+.4*np.sin(2*np.pi*tt)); s=30*(1+.3*np.cos(2*np.pi*tt)); F=project("s",tt,Q,s,V=6000.)
    T={"t_span":[0,1],"t_eval":{"start":0,"stop":1,"num":49}}
    d=study(F,"sw",{"kind":"scenarios","sweep":{"asm1_local.muH":[3.,6.]},"time":T,"streams":["effluent"],"limits":[dict(stream="effluent",channel="SNH",max=30.,basis="time_above",allowed=.1),dict(stream="effluent",channel="SNH",max=20.,basis="mean"),dict(stream="effluent",channel="SNH",max=20.,basis="percentile",q=95.),dict(stream="effluent",channel="SNH",max=20.,basis="max"),dict(stream="effluent",channel="SNH",max=300.,basis="load",period=.5)]})
    run_study(d); c=study_results(d); print({k:{a:b for a,b in v.items() if "limit" in a} for k,v in c["comparison"].items()},{k:v for k,v in c["units"].items() if "limit" in k})
    print(chart(str(d),which=[f"limit_{i}" for i in range(1,6)]).summary)
    for n,s in chart_specs(d): 
        if "limit" in n: print(n,s.y,s.references)
    from aquakin_ui.results import analysis_view
    r=study_results(d); r["charts"]=study_charts(d); print([l for l in analysis_view(r)["lines"]], [ (x["title"],x["columns"][:8],x["rows"][:3]) for x in analysis_view(r)["tables"]][:3])
def steady():
    d=study(F,"st",{"kind":"simulate","observables":[{"stream":"effluent","channels":["SNH"]},{"stream":"effluent","channels":["COD","TN"]}]}); run_study(d); r=study_results(d); print("steady measured",r["measured"], check_study(d).warnings)
    d=study(F,"dy",{"kind":"simulate","time":{"t_span":[0,.1],"t_eval":[0,.1]},"observables":[{"stream":"effluent","channels":["SNH"]},{"stream":"effluent","channels":["COD","TN"]}]}); run_study(d); print("dynamic",list(read_results(d,"measured")["columns"]))
    print("streams steady keys", list(r["streams"]), list(r["streams"].get("effluent",{}))[:20])
def prev():
    (F/"o.csv").write_text("t [h],effluent.COD [kg/m3],effluent.SNH\n0,0.4,30\n24,0.5,31\n"); r=preview_table(str(F/"o.csv"),str(F/"flowsheet.yaml")); print(r["table"],r["data"],r["clock"],r["influents"])
    (F/"i.csv").write_text("t [h],Q [L/s],SNH [mg/L]\n0,100,30\n24,110,31\n"); r=preview_table(str(F/"i.csv"),str(F/"flowsheet.yaml")); print(r["table"],r["influents"])
def stale():
    d=study(F,"sim",{"kind":"simulate","streams":["effluent"],"time":{"t_span":[0,1],"t_eval":[0,.5,1]}}); run_study(d); fs=F/"flowsheet.yaml"; o=fs.read_text(); y=yaml.safe_load(o)
    y["units"]["tank"]["volume"]=600.; fs.write_text(yaml.safe_dump(y,sort_keys=False)); print(study_status(str(d))); print(query_results(str(d),"streams",["effluent.SNH"])); print(chart(str(d),["effluent"],["SNH"]).summary); print("study_results state",mp.study_results(str(d))["state"]); fs.write_text(o)
    y=yaml.safe_load(o); print(y["models"]); y["models"]["asm1_local"]["parameters"]={"muH":2.0}; fs.write_text(yaml.safe_dump(y,sort_keys=False)); print("s2",check_study(d).reasons); fs.write_text(o); print(check_study(d).state)
def win():
    T={"t_span":[0,24],"t_eval":{"start":0,"stop":24,"num":25},"time_unit":"h"}; d=study(F,"h",{"kind":"simulate","streams":["effluent"],"time":T}); run_study(d)
    r=read_results(d,"streams",columns=["effluent.SNH","effluent.Q"],t=(7,14)); print(r["t"]); 
    p=Plant.from_spec(F/"flowsheet.yaml"); sol=p.solve((0,24),t_eval=np.arange(25.),time_unit="h"); print("py t", [x for x in np.asarray(sol.t) if x!=round(x)])
    s=p.stream(sol,"effluent"); c=np.asarray(s.C)[:,s.model.species_index["SNH"]]; q=np.asarray(s.Q); T_=np.arange(25)
    for a,b in ((7,14),(7,8),(13,14),(14,16)):
        try:
            e=p.evaluate(sol,None,EvaluationSettings(window=(a,b),limits=(Limit("effluent","SNH",20.),Limit("effluent","SNH",20.,basis="max")))); k=(T_>=a)&(T_<=b); print(a,b,e.window,e.effluent.get("SNH"),e.compliance[0].value if hasattr(e,"compliance") else "", "true",np.trapezoid(c[k]*q[k],T_[k])/np.trapezoid(q[k],T_[k]))
        except Exception as x: print(a,b,"ERR",str(x)[:250])
    f=1/24
    from aquakin.integrate._common import native_time_factor
    for pu,u,n in (("d","h",24*28),("d","min",1440*2),("h","min",2880),("d","s",7200),("s","min",600),("s","h",48)):
        F_=native_time_factor(pu,u); g=np.arange(0.,n+1); b=g*F_/F_; print(pu,u,F_,"below",(b<g).sum(),"above",(b>g).sum(),"of",n, g[b<g][:12], g[b>g][:5])
for fn in (long,shortp,steady,prev,stale,win): probe(fn)
