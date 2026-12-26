import aquakin, pathlib, shutil, yaml, numpy as np, warnings
from aquakin.study import new_project
W=pathlib.Path("w6"); shutil.rmtree(W,ignore_errors=True); new_project(W,"bsm1"); f=W/"flowsheet.yaml"; e=yaml.safe_load(f.read_text())
n=[k for k,v in e["units"].items() if v["kind"]=="influent"][0]
e["units"][n]={"kind":"influent","model":"asm1","Q":18446.0,"lab":{"total_cod":420.0,"tkn":40.0,"ammonia":28.0,"alkalinity":330.0}}; f.write_text(yaml.safe_dump(e))
p=aquakin.Plant.from_spec(f); a=p.influents[n].at(0.); m=p.influents[n].model
from aquakin.plant.measures import measure_map
C=np.asarray(a.C); v=p.default_parameters(); g=lambda k: float(v[p.parameter_index("asm1."+k)]); d=dict(zip(m.species,C))
t=lambda b,x: float(d["SNH"]+d["SND"]+d["XND"]+b*(d["XB_H"]+d["XB_A"])+x*(d["XP"]+d["XI"]))
print("i_XB,i_XP plant",g("i_XB"),g("i_XP"),"TKN",t(g("i_XB"),g("i_XP")),"model",t(.086,.06), {k:round(float(x),2) for k,x in d.items()})
