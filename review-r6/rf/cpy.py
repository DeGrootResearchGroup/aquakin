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

import pathlib
t=pathlib.Path("../f/old/models/adm1.yaml").read_text().replace("name: adm1","name: myadm1",1)
m,w=load(t); C=dict(zip(m.species,map(float,m.default_concentrations())))
print("copy of 0.6.0 adm1 warn",w[:4],chans(m,C,["COD","TKN","TN"],conditions={"T":308.15}))
