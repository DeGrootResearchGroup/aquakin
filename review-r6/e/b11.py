from lib import *
def W(s): return [(w["class"],w["message"][:90]) for w in (check_study(s).warnings or [])]
@probe
def twice_reactor():
    d=project("w1","Q: 1.0")
    s=study(d,"f","kind: fisher\nreactor: {model: asm2d_tud, parameter_set: van_veldhuizen_1999, conditions: {T: 293.15}}\nexperiments: [{t_obs: [0.01,0.02]}]\nobserved: [SO]\nfree: [muH]\nsigma: 0.5")
    for i in range(2):
        try: run_study(s,replace=True); print(W(s))
        except Exception as e: print(type(e).__name__,str(e)[:300])
LIM=DECAY.replace("conditions:\n","positivity_limiter: {threshold: 1.0e-3}\nconditions:\n",1).replace("units: g/m3, default_concentration: 0}\n  - {name: B","units: g/m3, default_concentration: 1.0e-4}\n  - {name: B")
@probe
def twice_file_model():
    "limiter threshold > default -> ModelFileWarning, both runs"
    d=project("w2","Q: 100.0, composition: {A: 30.0}",model=LIM)
    s=study(d,"f","kind: simulate\nstreams: [effluent]"); e=study(d,"e","kind: evaluate\nsimulation: f")
    for i in range(2): run_study(s,replace=True); print(W(s))
    run_study(e); print("eval",W(e))
@probe
def steady_time_varying():
    "at t=0 Q=100+50 sin 1=142.07 -> A=30/(1+200/142.07)=12.46; stream Q same"
    d=project("w3","Q: '100+50*sin(2*pi*t+1)', composition: {A: 30.0}")
    s=study(d,"f","kind: simulate\nstreams: [effluent]"); run_study(s); print(study_results(s)["streams"], 30/(1+200/(100+50*np.sin(1))),W(s))
@probe
def set_plus_params_flow():
    "flowsheet: asm3 koch + parameters, study parameters on top, scenario; summary of parameters"
    FL=FLOW.replace("decay: {source: models/decay.yaml}","asm3: {source: shipped, parameter_set: koch_2000, parameters: {muA: 1.0}}").replace("model: decay","model: asm3")
    d=project("w4","Q: 100.0, composition: {SS: 100.0, SNH4: 20.0, XH: 30.0, XA: 1.0}",flow=FL)
    s=study(d,"f","kind: scenarios\nparameters: {asm3.bH_O2: 0.25}\nscenarios: {a: {}, b: {asm3.muA: 1.3}, c: {asm3.qSTO: 5}}\nstreams: [effluent]"); run_study(s)
    for n in "abc":
        q=yaml.safe_load((s/f"results/scenarios/{n}/parameters.yaml").read_text()); print(n,{k:q["asm3."+k] for k in("muA","bH_O2","qSTO","kH")})
    m=aquakin.load_model("asm3",parameter_set="koch_2000"); print({k:float(m.default_parameters()[m.param_index[k]]) for k in("muA","bH_O2","qSTO","kH")})
    freeze_study(s); run_study(s,replace=True) ; q=yaml.safe_load((s/"results/scenarios/a/parameters.yaml").read_text()); print("frozen",{k:q["asm3."+k] for k in("muA","bH_O2","qSTO","kH")}, read_table(s/"results/comparison.csv")["effluent.COD"])
@probe
def set_two_entries():
    "same model with and without set under two names? "
    FL=FLOW.replace("decay: {source: models/decay.yaml}","asm3: {source: shipped, parameter_set: koch_2000}\n  other: {source: shipped}")
    project("w5","Q: 1.0",flow=FL.replace("model: decay","model: asm3")); aquakin.Plant.from_spec("work/w5/flowsheet.yaml")
