import warnings; warnings.simplefilter("ignore")
import dataclasses,sys,tempfile,yaml,time,numpy as np,jax,jax.numpy as jnp,aquakin,resource
from aquakin.plant import *
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.plant.interfaces import ADM1toASM1,ASM1toADM1
from aquakin.plant.streams import Stream
from aquakin.schema.loader import load_model_from_file,shipped_model_data
print(aquakin.__file__)
S=dict(SI=30.,SS=50.,XI=1500.,XS=300.,XP=900.,XB_H=2000.,XB_A=200.,SNH=30.,SND=5.,XND=20.,SALK=7.)
A=aquakin.load_model("asm1"); D=aquakin.load_model("adm1")
def cp(base,name=None,values={},units={},reverse=False,drop=(),species=None):
    d=shipped_model_data(base); P=dict(d["parameters"])
    for k,u in units.items(): P[k]={**{a:b for a,b in P[k].items() if a not in("bounds","prior","transform")},"units":u}
    for k,v in values.items(): P[k]={**P[k],"value":v}
    if reverse: P=dict(reversed(P.items()))
    sp=d["species"]
    if species=="reverse": sp=dict(reversed(sp.items())) if isinstance(sp,dict) else sp[::-1]
    d={**d,"parameters":P,"species":sp,"model":{**d["model"],"name":name or base}}
    f=tempfile.mktemp(suffix=".yaml"); open(f,"w").write(yaml.safe_dump(d,sort_keys=False)); return load_model_from_file(f)
def drop(m,names):
    k=[p for p in m.parameters if p not in names]; dv=m.default_parameters()
    return dataclasses.replace(m,parameters=k,param_index={p:i for i,p in enumerate(k)},_default_parameters=jnp.asarray([dv[m.param_index[p]] for p in k]))
def tr(n,f):
    try: r=f()
    except Exception as e: r=f"{type(e).__name__}: {str(e)[:330]}"
    if r is not None: print(n,"|",r,flush=True)
def line(a=A,d=D,ta=None,td=None,a2=None,direct=False,fm=None):
    a2=a2 or a; ta=ta or a; td=td or d; p=Plant("l",time_unit="d")
    if not direct: p.add_unit(CSTRUnit("sludge",a,10.,["in"],conditions={"T":293.15}))
    p.add_unit(ADM1DigesterUnit(name="digester",model=d,volume=3400.,conditions={"T":308.15},input_port_names=["feed"])); p.add_unit(CSTRUnit("back",a2,10.,["in"],conditions={"T":293.15}))
    F=(fm or a).influent(S,Q=170.,T=293.15)
    if direct: p.add_influent("feed",F,to="digester.feed",translator=ASM1toADM1(ta,td))
    else: p.add_influent("feed",F,to="sludge.in"); p.connect("sludge","digester.feed",translator=ASM1toADM1(ta,td))
    p.connect("digester","back.in",translator=ADM1toASM1(td,ta)); return p
def rec(p,params=None,compiled=False):
    p.check(); ov={"sludge":p.units["sludge"].model.concentrations(S,base="zero")} if "sludge" in p.units else {}
    q=p.compile() if compiled else p
    y=p.initial_state(overrides=ov); pr=p.default_parameters() if params is None else params
    i,_,_=q._unit_inputs_and_signals(0.,q._split_state(y),pr); return {(k,l):s.C for k,v in i.items() for l,s in v.items()}
