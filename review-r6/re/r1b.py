import warnings, shutil, pathlib, time, numpy as np, yaml, aquakin
from aquakin.study import run_study, check_study, study_results, read_table
from aquakin.study.study import load_study,_observations,study_plant
P=pathlib.Path; W=P(__file__).parent/"w1b"; shutil.rmtree(W,ignore_errors=True); W.mkdir()
M="""model: {name: m, version: "1", description: x}
species:
  - {name: A, description: a, units: g/m3, default_concentration: 0}
  - {name: B, description: b, units: g/m3, default_concentration: 0}
  - {name: N, description: n, default_concentration: 0}
conditions: [{name: T, units: K, default: 293.15}]
reactions:
  - {name: d, rate: "k*[A]", parameters: {k: {value: 1.0, units: 1/d, bounds: [0.001, 100]}}, stoichiometry: {A: -1, B: 0.5, N: 0.5}}
"""
F="""format: 2
aquakin: 0.6.0
name: p
models:
  %(m)s: {source: %(src)s}
units:
  feed: {kind: influent, model: %(m)s, Q: 100.0, composition: {%(c)s}}
  tank: {kind: cstr, model: %(m)s, volume: 100.0, input_port_names: [inlet]%(x)s}
connections: ["feed.out -> tank.inlet"]
streams: {effluent: tank.out}
options: {time_unit: d}
"""
def proj(n,**k):
    d=W/n; (d/"models").mkdir(parents=True); (d/"models/m.yaml").write_text(M); (d/"flowsheet.yaml").write_text(F%k); return d
def st(d,n,cfg,**csv):
    s=d/"studies"/n; s.mkdir(parents=True); (s/"study.yaml").write_text(yaml.safe_dump({"study":cfg}))
    for f,t in csv.items(): (s/(f+".csv")).write_text(t)
    return s
d=proj("a",m="m",src="models/m.yaml",c="A: 20.0",x=", conditions: {T: 293.15}")
# ADM1 VFA, ordinary: mg/L in the lab, model kg COD/m3
d=proj("b",m="adm1",src="shipped",c="X_c: 10.0",x=", conditions: {T: 293.15}")
m=aquakin.load_model("adm1"); print({k:m.species_units[k] for k in m.species if k.lower().startswith("s_ac") or k.lower() in("sac","spro","s_pro")}, list(m.species)[:8])
ac,pr=[k for k in m.species if k.lower() in("sac","s_ac","spro","s_pro")][:2]
for c,h in ((ac,f"effluent.{ac} [mg/L]"),(f"VFA = [{ac}] + [{pr}]","effluent.VFA [mg/L]")):
    s=st(d,"v"+c[:3],dict(kind="calibrate",free=["adm1."+m.parameters[0]],observables=[dict(stream="effluent",channels=[c])],data="data.csv",sigma=1.0),data="t,"+h+"\n1,200\n2,250\n")
    p=study_plant(s,load_study(s)).build(); 
    try: print(h,_observations(s,load_study(s),p)[1].ravel())
    except Exception as e: print(h,e)
from aquakin.plant.measures import channel_unit
print("channel_unit VFA:",channel_unit(m,f"VFA = [{ac}] + [{pr}]","d"))
