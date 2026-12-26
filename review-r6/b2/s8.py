from common import *
import warnings, json
from aquakin.study import *
from aquakin.study import read_results, run_study, study_results, check_study
from aquakin.study.species_references import study_references
from aquakin.plant import characterize_influent
def ch():
    m=aquakin.load_model("asm1"); ix=m.species_index
    for lab in (dict(total_cod=600.,tkn=60.,filtered_cod=100.),dict(total_cod=300.,tkn=40.,filtered_cod=55.)):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); c=np.asarray(characterize_influent(m,flow=1000.,**lab).C)[0]
        print(lab,{k:round(float(c[ix[k]]),2) for k in ("SI","SS","XI","XS","XB_H","XP")},"soluble",round(float(c[ix["SI"]]+c[ix["SS"]]),2),[str(x.message)[:90] for x in w])
def refs():
    f=B/"work/tb"; g=B/"work/refs"; shutil.rmtree(g,ignore_errors=True); shutil.copytree(f,g,ignore=shutil.ignore_patterns("studies")); 
    T={"t_span":[0,1]}
    S={"col":{"kind":"simulate","streams":["eff"]},"chan":{"kind":"simulate","observables":[{"stream":"eff","channels":["SS"]}]},"expr":{"kind":"simulate","observables":[{"stream":"eff","channels":["BOD = 0.65*([SS]+[XS])"]}]},"weights":{"kind":"simulate","observables":[{"stream":"eff","channels":[{"measure":"b","weights":{"SS":1.0}}]}]},"tab":{"kind":"simulate","influents":{"feed":"w.csv"},"streams":["eff"]},"init":{"kind":"simulate","initial_state":"y.yaml","time":T,"streams":["eff"]},"lim":{"kind":"evaluate","simulation":"chan","limits":[{"stream":"eff","channel":"SS","max":1}]},"evch":{"kind":"evaluate","simulation":"chan","channels":["SS"]},"evexpr":{"kind":"evaluate","simulation":"chan","limits":[{"stream":"eff","channel":"x = [SS]*2","max":1}]},"scn":{"kind":"scenarios","streams":["eff"],"scenarios":{"a":{"influents":{"feed":"w.csv"}},"b":{}}},"sclim":{"kind":"scenarios","streams":["eff"],"scenarios":{"a":{"asm1.muH":3.}},"limits":[{"stream":"eff","channel":"SS","max":1}]},"rank":{"kind":"rank","free":["asm1.muH"],"t_obs":[1],"candidates":[{"name":"a","observables":[{"stream":"eff","channels":["SS"]}],"sigma":1.}]},"rankb":{"kind":"rank","free":["asm1.muH"],"t_obs":[1],"candidates":[{"name":"a","observables":[{"stream":"eff","channels":["SNH"]}],"sigma":1.}],"base":{"name":"b","observables":[{"stream":"eff","channels":["SS"]}],"sigma":1.}},"reac":{"kind":"fisher","reactor":{"model":"asm1"},"experiments":[{"initial":{"SS":1.}}],"observed":["SNH"],"free":["muH"],"sigma":1.,"t_obs":[1]}}
    for n,s in S.items():
        d=study(g,n,s); (d/"w.csv").write_text("t,Q,SS\n0,1,1\n1,1,1\n"); (d/"y.yaml").write_text("tank: {SS: 1.0}\n")
    r=study_references(g,g/"flowsheet.yaml",["SS"],model_file=None); txt=json.dumps(r if isinstance(r,list) and r and isinstance(r[0],dict) else [str(x) for x in r]); print({n:(f"studies/{n}" in txt or f"'{n}'" in txt or f"{n}:" in txt or f" {n} " in txt) for n in S}); print(txt[:2500])
def prof():
    f=B/"work/dk"; K=["r.k1","r2.k2"]
    for k,e in (("calibrate",{}),("profile",{"profile":K[0],"grid":[5e-5,1e-4,1.5e-4,2e-4]})):
        for dt in (None,30.):
            d=study(f,"rr_"+k,{"kind":k,"reactor":{"model":"../../models/decay.yaml","integrator":{"dtmax":dt} if dt else {}},"experiments":[{"data":"r.csv","initial":{"A":1e-3}}],"observed":["A","B"],"free":K,"sigma":[1e-5,1e-5],"time_unit":"h",**e}); (d/"r.csv").write_text("t,A,B\n1,7e-4,2.8e-4\n3,3.4e-4,5e-4\n8,5e-5,4.5e-4\n")
            try: run_study(d); print(k,dt,str(study_results(d)["summary"])[:260])
            except Exception as x: print(k,dt,"ERR",str(x)[:200])
    d=study(f,"fdt",{"kind":"fisher","free":["decay.r.k1","decay.r2.k2"],"observables":[{"stream":"eff","channels":["A","B"]}],"sigma":1e-5,"t_obs":[60,600],"time_unit":"min","integrator":{"dtmax":30.}}); print(run_study(d).warnings, study_results(d)["summary"]["std"])
for fn in (ch,refs,prof): probe(fn)
