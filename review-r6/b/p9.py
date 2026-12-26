from common import *
from aquakin.study import *
from aquakin.study import run_study, study_results, read_results, check_study, study_charts
from aquakin.mcp.charts import chart
from aquakin.mcp.projects import query_results
from aquakin_ui.results import analysis_view, steady_table
from aquakin.plant import PlantObservable, calibrate_plant
from aquakin import PriorConfig
def pyplant():
    g=B/"work"/"p3"; o=np.loadtxt(g/"studies/cal_u/obs.csv",delimiter=",",skiprows=1); p=Plant.from_spec(g/"flowsheet.yaml"); prm=p.parameter_values({"asm1_local.KS":15.0}); FREE=["asm1_local.muH","asm1_local.bH"]
    x=calibrate_plant(p,o[:,[2,1]],o[:,0]*24,FREE,observables=[PlantObservable("effluent",("SNH","COD"))],observation_units={"COD":"kg/m3"},t_span=(0,42),params=prm,time_unit="h",loss="nll",sigma=np.array([.1,.003]),priors=PriorConfig(use_model=False),laplace=True); print({k:x.params_named[k] for k in FREE},x.params_named_std)
def profile_label():
    d=B/"work/p3/studies/prof"; s=yaml.safe_load((d/"study.yaml").read_text())["study"]; s.update(delta=.2); d2=d.parent/"prof68"; shutil.rmtree(d2,ignore_errors=True); d2.mkdir(); shutil.copy(d/"obs.csv",d2); (d2/"study.yaml").write_text(yaml.safe_dump({"study":s}))
    run_study(d2); r=study_results(d2); print(r["summary"]); print(analysis_view(r)["lines"])
def stale_chart():
    d=B/"work/p5b/studies/sw"; s=yaml.safe_load((d/"study.yaml").read_text()); s["study"]["limits"][0]["basis"]="mean"; s["study"]["limits"][0].pop("allowed",None); 
    (d/"study.yaml").write_text(yaml.safe_dump(s)); print(run_study(d,replace=True).state); print(chart(str(d),which=["limit_1"]).summary.splitlines()[-1])
    s["study"]["limits"][0]["max"]=50.; (d/"study.yaml").write_text(yaml.safe_dump(s)); print(check_study(d).state, chart(str(d),which=["limit_1"]).summary)
    d=B/"work/p5b/studies/dy"; shutil.rmtree(d,ignore_errors=True); d.mkdir(); (d/"study.yaml").write_text(yaml.safe_dump({"study":{"kind":"simulate","streams":["effluent"],"time":{"t_span":[0,1],"t_eval":[0,.5,1]}}})); run_study(d)
    fs=B/"work/p5b/flowsheet.yaml"; o=fs.read_text(); y=yaml.safe_load(o); y["units"]["tank"]["volume"]=600.; fs.write_text(yaml.safe_dump(y,sort_keys=False)); print(check_study(d)); print(query_results(str(d),"streams",["effluent.SNH"])); print(chart(str(d),["effluent"],["SNH"]).summary); fs.write_text(o)
def steady_ev():
    f=project("p9"); d=study(f,"st",{"kind":"simulate","streams":["effluent"]}); run_study(d); e=study(f,"ev",{"kind":"evaluate","simulation":"st","limits":[dict(stream="effluent",channel="TN",max=30.)],"indices":True}); run_study(e); q=study_results(e)["evaluation"]
    p=Plant.from_spec(f/"flowsheet.yaml"); 
    from aquakin.plant.performance import EvaluationSettings
    ss=p.steady_state(); from aquakin.plant.results import PlantSolution
    x=p.streams_at(ss.state) if hasattr(p,"streams_at") else None
    print(q["effluent"]["TN"],q["indices"],study_results(d)["streams"]["effluent"]["SNH"], float(p.outputs_at(0.,ss.state,p.default_parameters())[("tank","out")].C[p.units["tank"].model.species_index["SNH"]]))
for fn in (pyplant,profile_label,stale_chart,steady_ev): probe(fn)
