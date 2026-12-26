from common import *
from aquakin.study import *
from aquakin.study import run_study, study_results, read_results, check_study
from aquakin.plant.performance import EvaluationSettings, Limit
t=np.arange(0,4.0001,1/24); Q=20000*(1+.4*np.sin(2*np.pi*t)); snh=30*(1+.3*np.cos(2*np.pi*t))
f=project("p2",t,Q,snh,V=6000.)
LIM=[dict(stream="effluent",channel="SNH",max=20.,basis="mean",period=24.),dict(stream="effluent",channel="TN",max=30.,basis="percentile",q=95.),dict(stream="effluent",channel="SNH",max=30.,basis="time_above",allowed=.1),dict(stream="effluent",channel="TN",max=30.,basis="load",period=12.)]
SIM={"kind":"simulate","streams":["effluent"],"initial_state":"steady","parameters":{"asm1_local.muH":5.0},"time":{"t_span":[0,72],"t_eval":{"start":0,"stop":72,"num":145},"time_unit":"h"},"observables":[{"stream":"effluent","channels":["SNH","TN","TSS","BOD5 = 0.65*[SS]"]}]}
def pyrun():
    p=Plant.from_spec(f/"flowsheet.yaml"); prm=p.parameter_values({"asm1_local.muH":5.0})
    y0=p.steady_state(prm).state
    sol=p.solve((0,72),t_eval=np.linspace(0,72,145),params=prm,y0=y0,time_unit="h"); return p,prm,sol
def sim():
    global D; D=study(f,"sim",SIM); print(run_study(D))
    global P; P=pyrun(); p,prm,sol=P
    s=p.stream(sol,"effluent"); r=read_results(D,"streams")
    m=s.model
    print("maxdiff", max(np.abs(np.array(r["columns"][f"effluent.{x}"])-np.asarray(s.C)[:,i]).max() for i,x in enumerate(m.species)), np.abs(np.array(r["columns"]["effluent.Q"])-np.asarray(s.Q)).max(), r["time_unit"], r["units"]["effluent.Q"])
    st=read_results(D,"streams",columns=["effluent.SNH"],stats=True); q=np.asarray(s.Q);c=np.asarray(s.C)[:,m.species_index["SNH"]]; tt=np.asarray(sol.t)
    print(st["streams"], np.trapezoid(q*c,tt)/np.trapezoid(q,tt), np.trapezoid(q*c,tt)/72, st["stats"]["effluent.SNH"]["time_mean"],np.trapezoid(c,tt)/72)
    st=read_results(D,"streams",columns=["effluent.SNH"],stats=True,t=(24,72)); k=tt>=24
    print(st["streams"], np.trapezoid(q[k]*c[k],tt[k])/np.trapezoid(q[k],tt[k]),st["t_range"],st["units"])
    print("feed rebuilt/influent"); r2=read_results(D,"streams",columns=["feed.SNH","feed.Q"],t=(6,7)); print(r2["t"],r2["columns"], 30*(1+.3*np.cos(2*np.pi*.25)))
def ev():
    d=study(f,"ev",{"kind":"evaluate","simulation":"sim","window":[24,72],"limits":LIM,"indices":True,"costs":{"energy_price":0.2,"carbon_price":1.0,"sludge_disposal_price":300.},"grid_factor":.5,"do_saturation":9.0})
    print(run_study(d)); r=study_results(d); e=r["evaluation"]
    from aquakin.plant.cost import CostFactors
    p,prm,sol=P
    x=p.evaluate(sol,None,EvaluationSettings(limits=tuple(Limit(**l) for l in LIM),window=(24,72),indices=True,cost_factors=CostFactors(energy_price=.2,carbon_price=1.,sludge_disposal_price=300.),grid_factor=.5,do_saturation=9.0)).as_dict()
    def cmp(a,b,path=""):
        if isinstance(a,dict):
            for k in set(a)|set(b): cmp(a.get(k),b.get(k),path+"/"+str(k))
        elif isinstance(a,(list,tuple)): 
            for i,(u,v) in enumerate(zip(a,b)): cmp(u,v,path+f"/{i}")
        elif isinstance(a,float) and b is not None:
            if abs(a-b)>1e-9*max(abs(a),1): print("DIFF",path,a,b)
        elif a!=b: print("DIFF",path,a,b)
    c=x.pop("compliance"); cmp(e,x); 
    for i,l in enumerate(c): print({k:(v,r["table"][k][i]) for k,v in l.items()})
    print(e["window"],e["effluent"],e["energy"],e["sludge"],e["cost"],e["carbon"],e["indices"],e["notes"])
    d2=study(f,"sim_nostates",{**SIM,"states":"none"}); run_study(d2)
    d3=study(f,"ev2",{"kind":"evaluate","simulation":"sim_nostates","window":[24,72],"limits":LIM,"indices":True}); run_study(d3); r3=study_results(d3)
    cmp(r3["evaluation"]["effluent"],e["effluent"]); print(r3["table"]["value"],r["table"]["value"],r3["evaluation"]["notes"])
    b=study_mass_balance(D); x=p.mass_balance(sol,components=("COD","N","P"))
    for n,c in b["components"].items(): print(n,c["inflow"],x.components[n].inflow,c["relative_imbalance"],c["closed"])
def scen():
    s={k:v for k,v in SIM.items() if k!="kind"}; s["parameters"]={"asm1_local.muH":5.0}
    d=study(f,"sc",{"kind":"scenarios",**s,"scenarios":{"base":{},"slow":{"asm1_local.muH":3.0},"kn":{"asm1_local.KOH":0.3}},"window":[24,72],"limits":LIM,"indices":True})
    print(run_study(d)); r=study_results(d)
    ev=study_results(f/"studies"/"ev")
    c=r["comparison"]; print({k:v for k,v in c["base"].items() if "SNH" in k or "limit" in k or "asm1" in k or k=="compliant"}); print(c["slow"]["asm1_local.muH"],c["slow"]["effluent.TN"],r["units"].get("effluent.TN"),r["units"].get("limit_4"))
    print("sim=base",ev["evaluation"]["effluent"]["TN"],c["base"]["effluent.TN"], ev["table"]["value"])
    print(read_results(d,"streams",columns=["effluent.SNH"],stats=True,scenario="slow")["stats"])
for fn in (sim,ev,scen): probe(fn)
