import warnings,aquakin,numpy as np,jax.numpy as jnp,sys
from aquakin.plant import *
from aquakin.plant.calibrate import PlantObservable
from aquakin.plant.saved.writer import measured_columns
print("#",aquakin.__file__)
def load(t,**k):
    open("m.yaml","w").write(t)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=aquakin.load_model_from_file("m.yaml",**k)
    return m,[str(x.message)[:170] for x in w]
def chans(m,C,chs,**kw):
    p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("tank",m,volume=1.,input_port_names=("in",),**kw)); p.add_influent("feed",InfluentSeries.constant(m,C,Q=1e-6),to="tank.in"); p.register_stream("effluent","tank.out")
    y=p.state_from_named({"tank":{s:C.get(s,0.) for s in m.species}}); sol=p.solve((0,1e-6),y0=y,t_eval=jnp.array([0,1e-6]))
    r={}
    for c in chs:
        try: r.update({c:round(float(v[-1]),4) for v in measured_columns(p,sol,[PlantObservable("effluent",[c])],p.default_parameters()).values()})
        except Exception as e: r[c]=repr(e)[:160]
    return r
N="""model: {{name: den, description: own}}
species:
  - {{name: SNH, units: g_N/m3, composition: {{COD: 0.0, N: 1.0}}, default_concentration: 4}}
  - {{name: {no}, units: g_N/m3, composition: {{{c}}}, default_concentration: 10}}
  - {{name: SS, units: g_COD/m3, composition: {{COD: 1.0}}, default_concentration: 10}}
  - {{name: SO, units: g_O2/m3, composition: {{COD: -1.0}}, default_concentration: 2}}
parameters: {{k: {{value: 1.0, units: 1/d}}, kn: {{value: 1.0, units: 1/d}}}}
reactions:
  - {{name: nitrif, rate: "kn*[SNH]", stoichiometry: {{SNH: -1, {no}: 1, SO: -4.57}}}}
  - {{name: denit, rate: "k*[SS]", stoichiometry: {{SS: -2.86, {no}: -1}}}}
"""
for no,c in (("SNO","N: 1.0"),("SNO","COD: -4.57, N: 1.0"),("nitrate","N: 1.0")):
    m,w=load(N.format(no=no,c=c)); print(no,c,"\n  warn:",w,"\n  ",chans(m,{"SNH":4.,no:10.},["TKN","NOx","TN"]))
    for f in ("check_nitrogen",):
        try: print("  ",f,getattr(m,f)())
        except Exception as e: print("  ",f,repr(e)[:200])
G="""model: {name: dig, description: own}
species:
  - {name: S_ac, units: %s, composition: {COD: 1.0}, default_concentration: 1.0}
  - {name: S_ch4, units: %s, composition: {COD: 1.0}, default_concentration: 0.05}
parameters: {k: {value: 1.0, units: 1/d}}
reactions: [{name: up, rate: "k*[S_ac]", stoichiometry: {S_ac: -1, S_ch4: 1}}]
"""
for u,f in (("kg_COD/m3",1),("g_COD/m3",1000)):
    m,w=load(G%(u,u)); print("gas",u,"warn",w,chans(m,{"S_ac":.25*f,"S_ch4":.06*f},["COD"]))
# old copies of shipped files
import pathlib
for f in ("asm1","adm1"):
    t=pathlib.Path("../f/oldfix/%s.yaml"%f).read_text().replace("name: "+f,"name: my"+f,1)
    m,w=load(t); C=dict(zip(m.species,map(float,m.default_concentrations())))
    kw={"conditions":{"T":293.15 if f=="asm1" else 308.15}} 
    try: print("copy of 0.6.0",f,"warn",[x for x in w][:4],chans(m,C,["COD","TKN","NOx","TN"],**kw))
    except Exception as e: print(f,repr(e)[:200])
