from lib import *
import jax.numpy as jnp
W=P("/tmp/claude-0/s/454775769116/scratchpad/e/work/ps"); shutil.rmtree(W,ignore_errors=True); W.mkdir(parents=True)
def mf(n,t): (W/n).write_text(t); return W/n
def rate(m, r, T, **c):
    C=m.concentrations(c) if c else m.default_concentrations()
    cond=m.default_conditions().with_(T=T)
    out=m.rates(C, m.default_parameters(), cond.fields if hasattr(cond,'fields') else cond, 0)
    return float(out[m.reaction_names.index(r)])
@probe
def bsm1_builder():
    "build_bsm1(asm1) vs build_bsm1(asm1+bsm set): both should give published 1.73"
    from aquakin.plant.bsm import build_bsm1
    F={"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,"SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
    for ps in (None,"bsm","petersen_2002_zele"):
        m=aquakin.load_model("asm1",parameter_set=ps); p=build_bsm1(m); p.add_influent("feed",m.influent(F,Q=18446.0))
        ss=p.steady_state(); n=p.named_state(ss.state); print(ps, bool(ss.converged), n["tank5"]["SNH"],n["tank5"]["SNO"], p.units["tank5"].conditions, p.default_parameters()[p.parameter_index("asm1.muA")])
        if ps is None: 
            p.to_spec(W/"bsm1/flowsheet.yaml")
@probe
def bsm1_spec_with_set():
    "flowsheet entry parameters: 19 values + parameter_set petersen(10C) : value at 15 read at 10C ref"
    d=yaml.safe_load((W/"bsm1/flowsheet.yaml").read_text()); print(d["models"], {k:v.get("conditions") for k,v in d["units"].items() if "conditions" in v})
    for ps,keep in ((None,1),("bsm",1),("bsm",0),("petersen_2002_zele",1)):
        e=yaml.safe_load((W/"bsm1/flowsheet.yaml").read_text())
        if ps: e["models"]["asm1"]["parameter_set"]=ps
        e["models"]["asm1"].pop("sha256",None)
        if not keep: e["models"]["asm1"].pop("parameters")
        p=aquakin.Plant.from_spec(e, base_dir=W/"bsm1"); ss=p.steady_state(); print(ps,keep,p.named_state(ss.state)["tank5"]["SNH"])
@probe
def derived_own_values():
    "derived model sets own muA=0.3, ref 293.15; then a set is loaded: who wins?"
    f=mf("d.yaml","model: {name: d, extends: asm1}\nparameters:\n  muA: {value: 0.3}\n")
    m=aquakin.load_model_from_file(f,parameter_set="bsm"); print(m.default_parameters()[m.param_index["muA"]]); print(m.parameter_set.values["muA"]); print([l for l in m.summary().splitlines() if "muA" in l])
@probe
def derived_celsius():
    "variant changes T condition to degC; k at 20C for petersen should be same"
    f=mf("dc.yaml","model: {name: dc, extends: asm1}\nconditions:\n  - {name: T, units: degC, default: 20}\n")
    try: m=aquakin.load_model_from_file(f,parameter_set="petersen_2002_zele")
    except Exception as e: print("refused",e); 
@probe
def temps():
    "Rate at the set's temperature equals the printed; at others theta"
    for mod,ps in [("asm3","koch_2000"),("asm1","bsm"),("asm1","petersen_2002_zele"),("asm2d","gernaey_2004"),("wats_sewer","nielsen_2004_high"),("asm3_biop","makinia_2005"),("asm2d_tud","meijer_2004_lab_ao")]:
        a=aquakin.load_model(mod); b=aquakin.load_model(mod,parameter_set=ps)
        print(mod,ps,"complete?",b.parameter_set.covers, {k:(v.value,v.temperature,v.theta) for k,v in list(b.parameter_set.values.items())[:4]})
        print("   n values",len(b.parameter_set.values),"changed", sum(float(a.default_parameters()[a.param_index[k]])!=v.value for k,v in b.parameter_set.values.items()))
@probe
def study_reactor_ps():
    "reactor fisher study with parameter_set and parameters on top, extends file"
    d=project("ps1","Q: 1.0"); (d/"models/v.yaml").write_text("model: {name: v, extends: asm3}\n")
    for mod in ("asm3","../../models/v.yaml"):
        s=study(d,"f"+str(len(mod)),f"kind: fisher\nreactor: {{model: {mod}, parameter_set: koch_2000, conditions: {{T: 293.15}}}}\nexperiments: [{{initial: {{SS: 60, XH: 1000}}, t_obs: [0.01,0.02,0.05]}}]\nobserved: [SS, SO]\nfree: [kSTO]\nsigma: 0.5\n" )
        try: run_study(s); print(study_results(s)["summary"] if "summary" in study_results(s) else study_results(s))
        except Exception as e: print(type(e),e)
    m=aquakin.load_model("asm3"); print(m.parameters[:50])
