from common import *
from aquakin.study import *
from aquakin.study import read_results, run_study, study_results, study_mass_balance, new_project
from aquakin.plant import PlantObservable
from aquakin.utils.result_files import read_named_values
f=B/"work"/"bsm2"
a=read_named_values(f/"studies/steady/results/final_state.yaml"); b=read_named_values(f/"studies/dry_weather/steady_state.yaml")
print("template state vs steady:",max((abs(a[u][k]-b[u][k])/(abs(a[u][k])+1e-6),u,k) for u in a for k in a[u]))
OBS=[{"stream":"digester.effluent","channels":["COD","TSS","TKN","TN","S_ac","Q","T","pH"]},{"stream":"effluent","channels":["SNH","BOD5 = 0.65*([SS]+[XS])"]},{"stream":"digester","channels":["S_gas_ch4"]}]
S={"kind":"simulate","influents":{"influent":"dry_weather.csv"},"initial_state":"steady_state.yaml","time":{"t_span":[24,48],"t_eval":{"start":24,"stop":48,"num":49},"time_unit":"h"},"streams":["effluent","digester.effluent","reject"],"observables":OBS,"parameters":{"adm1.k_m_ac":7.0,"digester.T":310.15}}
def mk(name,s):
    d=study(f,name,s)
    for n in ("dry_weather.csv","steady_state.yaml"): shutil.copy(f/"studies/dry_weather"/n,d/n)
    return d
def sim():
    global P,D
    for drop in ((),("pH",),("pH","S_gas_ch4")):
        s={**S,"observables":[{**o,"channels":[c for c in o["channels"] if c not in drop]} for o in OBS]}; s["observables"]=[o for o in s["observables"] if o["channels"]]
        D=mk("short",s)
        try: print(run_study(D)); break
        except Exception as e: print("refused",type(e).__name__,e)
    spec=yaml.safe_load((f/"flowsheet.yaml").read_text()); u=spec["units"]["influent"]; print(u)
    p=Plant.from_spec(f/"flowsheet.yaml"); 
    from aquakin.plant.influent import read_influent_table
    m=p.influents["influent"].model
    ser=read_influent_table(f/"studies/dry_weather/dry_weather.csv",m)
    spec["units"]["influent"]={k:v for k,v in u.items() if k not in("Q","T","composition","units","series","time_unit","lab","fractions")}|{"series":str(f/"studies/dry_weather/dry_weather.csv")}
    p=Plant.from_spec(spec,base_dir=f)
    prm=p.parameter_values({"adm1.k_m_ac":7.0,"digester.T":310.15}); y0=p.state_from_named(b)
    sol=p.solve((24,48),t_eval=np.linspace(24,48,49),params=prm,y0=y0,time_unit="h"); P=(p,prm,sol)
    r=read_results(D,"streams")
    for name in ("effluent","digester.effluent","reject"):
        st=p.stream(sol,name,prm); d=max(np.abs(np.array(r["columns"][f"{name}.{x}"])-np.asarray(st.C)[:,i]).max() for i,x in enumerate(st.model.species)); print(name,d,np.abs(np.array(r["columns"][name+".Q"])-np.asarray(st.Q)).max(), r["columns"].get(name+".T",[None])[0], None if st.T is None else float(st.T[0]))
    print({k:v for k,v in r["units"].items() if k.startswith("digester")})
    mm=read_results(D,"measured"); print({k:(v[0],v[-1],mm["units"].get(k)) for k,v in mm["columns"].items()})
    st=p.stream(sol,"digester.effluent",prm)
    print("gas state",[ (n,x[-1]) for n,x in read_results(D,"states/digester",columns=["*"])["columns"].items()][-6:], )
    idx=study_results(D)["index"]["tables"]["states/digester"]; print(idx["units"]["digester"].get("S_gas_ch4"),idx["phases"]["digester"].get("S_gas_ch4"),idx["groups"].keys())
    s=read_results(D,"streams",columns=["digester.effluent.S_*","digester.effluent.COD"] if False else ["digester.effluent.S_ac"],stats=True); print(s)
    inf=read_results(D,"streams",columns=["influent.*"]); print("inf t0",{k:v[0] for k,v in inf["columns"].items()},[l for l in open(f/"studies/dry_weather/dry_weather.csv").read().splitlines() if l.startswith(("t","1.0,"))][:2])
def bal():
    b1=study_mass_balance(D); p,prm,sol=P; x=p.mass_balance(sol,components=("COD","N","P"),params=prm)
    for n,c in b1["components"].items(): print(n,{k:c[k] for k in("inflow","outflow","gas","accumulation","relative_imbalance","closed","notes")},x.components[n].inflow,x.components[n].gas)
    print(b1["window"],b1["gas_detail"])
def ev():
    d=study(f,"ev",{"kind":"evaluate","simulation":"short","window":[30,48],"indices":True,"costs":{"energy_price":.2,"carbon_price":1.,"sludge_disposal_price":300.},"grid_factor":.5,"limits":[dict(stream="effluent",channel="TN",max=18.,basis="mean",period=12.)]})
    run_study(d); e=study_results(d); p,prm,sol=P
    from aquakin.plant.cost import CostFactors; from aquakin.plant.performance import EvaluationSettings, Limit
    x=p.evaluate(sol,prm,EvaluationSettings(limits=(Limit("effluent","TN",18.,basis="mean",period=12.),),window=(30,48),indices=True,cost_factors=CostFactors(energy_price=.2,carbon_price=1.,sludge_disposal_price=300.),grid_factor=.5)).as_dict()
    def cmp(a,b,path=""):
        if isinstance(a,dict):
            for k in set(a)|set(b): cmp(a.get(k),b.get(k),path+"/"+str(k))
        elif isinstance(a,(list,tuple)):
            for i,(u,v) in enumerate(zip(a,b)): cmp(u,v,path+f"/{i}")
        elif isinstance(a,float) and b is not None:
            if abs(a-b)>1e-9*max(abs(a),1): print("DIFF",path,a,b)
        elif a!=b: print("DIFF",path,a,b)
    x.pop("compliance",None); cmp(e["evaluation"],x); print(json.dumps({k:v for k,v in e["evaluation"].items()},default=str)[:3500])
def rebuilt():
    r=read_results(D,"stream:digester.effluent"); q=read_results(D,"streams",columns=["digester.effluent.*"]); print("rebuilt",max(np.abs(np.array(r["columns"][k],float)-np.array(q["columns"][k],float)).max() for k in q["columns"]),r["units"]==q["units"],r["time_unit"])
    r=read_results(D,"stream:tank5.out",columns=["tank5.out.SO"],t=(30,31)); print(r)
    r=read_results(D,"stream:wastage",columns=["wastage.*"],stats=True); print(r["streams"]["wastage"]["load"]["XB_H"],r["streams"]["wastage"]["load_units"]["XB_H"],r["stats"]["wastage.T"]["mean"])
import json
for fn in (sim,bal,ev,rebuilt): probe(fn)
