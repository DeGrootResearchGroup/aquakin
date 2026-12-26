from lib import *
from aquakin.study import new_project
@probe
def lab_in_bsm1():
    "lab feed TKN 40, COD 420 in the bsm1 template (parameters i_XB .08,i_XP .06)"
    d=P("/tmp/claude-0/s/454775769116/scratchpad/e/work/lab"); shutil.rmtree(d,ignore_errors=True); new_project(d,"bsm1")
    e=yaml.safe_load((d/"flowsheet.yaml").read_text()); n=[k for k,v in e["units"].items() if v["kind"]=="influent"][0]; print(n,e["models"],e["units"][n])
    e["units"][n]={"kind":"influent","model":"asm1","Q":18446.0,"lab":{"total_cod":420.0,"tkn":40.0,"ammonia":28.0,"alkalinity":330.0}}
    (d/"flowsheet.yaml").write_text(yaml.safe_dump(e))
    s=study(d,"st",f"kind: simulate\nobservables:\n  - {{stream: {n}, channels: [TKN, COD, SNH]}}\n  - {{stream: effluent, channels: [TKN]}}\nstreams: [effluent]")
    try: run_study(s); print((s/"results/measured.yaml").read_text())
    except Exception as x: print(type(x).__name__,x)
    p=aquakin.Plant.from_spec(d/"flowsheet.yaml"); ss=p.steady_state()
    from aquakin.plant import performance
    f=p.influents[n].at(0.); m=p.influents[n].model
    from aquakin.plant.measures import measure_map
    W=measure_map(m,["TKN","COD"]).W
    C=np.asarray(f.C); v=p.default_parameters(); g=lambda k: float(v[p.parameter_index("asm1."+k)])
    sp=dict(zip(m.species,C)); dT=lambda ib,ip: sp["SNH"]+sp["SND"]+sp["XND"]+ib*(sp["XB_H"]+sp["XB_A"])+ip*(sp["XP"]+sp["XI"])
    print("TKN at run's params",dT(g("i_XB"),g("i_XP")),"at model defaults",dT(.086,.06), sp)
