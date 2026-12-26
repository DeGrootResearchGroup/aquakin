import sys,warnings,pathlib,aquakin,yaml,numpy as np
from aquakin.plant.measures import measure_map
d=yaml.safe_load(pathlib.Path("oldfix/asm1.yaml").read_text()); d["model"]["name"]="ours"
for s in d["species"]:
    if s["name"]=="SNO":
        s["composition"]={"N":1.0}; s.pop("excluded_from_lab_cod",None); s.pop("nitrogen_form",None)
d["parameters"]["i_own"]={"value":1.0,"units":"-"}
pathlib.Path("tmp/ours.yaml").write_text(yaml.safe_dump(d,sort_keys=False))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); m=aquakin.load_model_from_file("tmp/ours.yaml")
print(aquakin.__file__,"load warnings:",[str(x.message)[:120] for x in w if "ile <" not in str(x.message)])
import inspect
from aquakin.plant import InfluentSeries,Plant,CSTRUnit
import jax.numpy as jnp
feed=InfluentSeries.constant(m,{"SNO":10.,"SNH":2.,"SND":1.,"XND":1.},Q=100.)
p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("tank",m,volume=1e-3,conditions={"T":293.15}, input_port_names=("in",))); p.add_influent("feed",feed,to="tank.in"); p.name_stream("effluent","tank.out") if hasattr(p,"name_stream") else None
y=p.state_from_named({"tank":{s:0. for s in m.species}|{"SNO":10.,"SNH":2.,"SND":1.,"XND":1.}})
sol=p.solve((0,.01),y0=y,t_eval=jnp.array([0,.01]))


import aquakin.plant as ap
from aquakin.plant import Limit
from aquakin.plant.calibrate import PlantObservable
from aquakin.plant.saved.writer import measured_columns
p.register_stream("effluent","tank.out")
for ch in ("TKN","NOx","TN"):
    try: print(ch,{k:round(float(v[-1]),3) for k,v in measured_columns(p,sol,[PlantObservable("effluent",[ch])],p.default_parameters()).items()})
    except Exception as e: print(ch,repr(e)[:150])
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); e=p.evaluate(sol,settings=ap.EvaluationSettings(limits=[Limit("effluent","TKN",5.0)])); 
d={"effluent":e.effluent,"compliant":e.compliant}
print({k:v for k,v in d["effluent"].items() if k in("TKN","TN","NOx")}, "compliant",d.get("compliant"),[str(x.message)[:120] for x in w])
print("check_nitrogen",m.check_nitrogen())
