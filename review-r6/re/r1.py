import warnings, shutil, pathlib, time, numpy as np, yaml, aquakin
from aquakin.study import run_study, check_study, study_results, read_table
from aquakin.study.study import load_study,_observations,study_plant
P=pathlib.Path; W=P(__file__).parent/"w1"; shutil.rmtree(W,ignore_errors=True); W.mkdir()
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
# truth k=3 : A=20/4 (1-exp(-4t)), from A(0)=0? initial=0
t=np.linspace(.05,1.5,15); A=5*(1-np.exp(-4*t)); B=None
def tab(h,v): return "t,"+h+"\n"+"\n".join(f"{a},{b}" for a,b in zip(t,v))
def run(s):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: run_study(s)
        except Exception as e: return type(e).__name__+": "+str(e)[:230]
    r=study_results(s)["summary"]; return r.get("fitted") or r, r.get("at_bound"), [str(x.message)[:140] for x in w]
for i,(c,h,v) in enumerate([("A","effluent.A [mg/L]",A),("Asum = [A]","effluent.Asum [ug/L]",A*1e3),("Asum = [A]","effluent.Asum [nonsense]",A),("Asum = [A]","effluent.Asum",A)]):
    print(h, run(st(d,f"c{i}",dict(kind="calibrate",free=["m.d.k"],parameters={"m.d.k":2.0},observables=[dict(stream="effluent",channels=[c])],data="data.csv",estimate_sigma=True),data=tab(h,v))),flush=True)
s=st(d,"p",dict(kind="profile",free=["m.d.k","feed.A_factor"],profile="m.d.k",grid=[1.0,2.0,3.0,4.0],parameters={"m.d.k":2.0},observables=[dict(stream="effluent",channels=["Asum = [A]"])],data="data.csv",sigma=0.1),data=tab("effluent.Asum [kg/m3]",A*1e-3))
print("profile",run(s)); print((s/"results").exists() and [ (f.name,f.read_text()[:400]) for f in (s/"results").glob("profile.*")])
# species with no declared unit: plant and reactor
for h in ("effluent.N [kg/m3]","effluent.N [nonsense]"):
    s=st(d,"n"+h[-4],dict(kind="calibrate",free=["m.d.k"],observables=[dict(stream="effluent",channels=["N"])],data="data.csv",sigma=1.0),data=tab(h,A))
    p=study_plant(s,load_study(s)).build()
    try: print("plant undeclared",h,_observations(s,load_study(s),p)[1].ravel()[:2],A[:2])
    except Exception as e: print("plant undeclared",h,e)
N=10*(1-np.exp(-3*t))
for i,h in enumerate(("N [kg/m3]","N [nonsense]","N","B [kg/m3]","B [nonsense]")):
    v=N*(1e-3 if "kg" in h else 1)
    print("reactor",h,run(st(d,f"r{i}",dict(kind="calibrate",reactor={"model":"../../models/m.yaml"},experiments=[{"data":"data.csv","initial":{"A":20.0}}],observed=[h[0]],free=["d.k"],parameters={"d.k":2.0},estimate_sigma=True),data=tab(h,v))),flush=True)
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
