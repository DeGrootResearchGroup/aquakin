"""Users' subclasses of shipped units with awkward constructors: compiled against live, before and after an edit of a setting (RIGHT: the live plant built with the edit)."""
import warnings,copy,dataclasses,aquakin,numpy as np,jax.numpy as jnp
from dataclasses import dataclass,InitVar,field
from aquakin.plant import *
print(aquakin.__file__); m=aquakin.load_model("asm1"); T={"T":293.15}; AE=Aeration(kla=50.); CK="d"
class Extra(CSTRUnit):
    def __init__(self,name,volume,*,leak=0.,tags=()): super().__init__(name,m,volume,["in"],conditions=dict(T),aeration=AE); self.leak=leak; self.tags=list(tags)
class Litres(CSTRUnit):
    """The same argument names as the fields, converted."""
    def __init__(self,name,model,volume,input_port_names,conditions=None,**k): super().__init__(name,model,volume/1000.,input_port_names,conditions=conditions or dict(T),**k)
class Same(CSTRUnit):
    """Exactly the fields' names, volume converted from litres."""
    def __init__(self,**k): super().__init__(**{**k,"volume":k["volume"]/1000.})
Same.__init__.__signature__=__import__("inspect").signature(CSTRUnit.__init__)
class Star(CSTRUnit):
    def __init__(self,*a,**k): super().__init__(*a,**k)
@dataclass
class IV(CSTRUnit):
    hrt: InitVar[float]=None
    def __post_init__(self,hrt):
        if hrt is not None: self.volume=1000.*hrt
        super().__post_init__()
@dataclass
class Fld(CSTRUnit):
    factor: float=1.
    made: object=field(init=False,default=None)
    def __post_init__(self): self.made=jnp.full(3,self.volume*self.factor); super().__post_init__()
@dataclass
class NoInitF(CSTRUnit):
    note: str=field(default="x",init=False)
class Kept(CSTRUnit):
    def __init__(self,name,volume): super().__init__(name,m,volume,["in"],conditions=dict(T)); self._doubled=2*volume
class Mbr(MBRUnit):
    def __init__(self,name,volume): super().__init__(name=name,model=m,volume=volume,waste_flow=10.,conditions=dict(T),aeration=AE)
class Tak(TakacsClarifier):
    def __init__(self,name,area): super().__init__(name,m,area=area,height=4.,underflow_Q=300.)
class Sto(StorageTank):
    def __init__(self,name,volume): super().__init__(name,m,volume,output_flow=900.)
class Pi(PrimaryClarifier):
    def __init__(self,name,volume): super().__init__(name,m,volume=volume,f_PS=.01)
class New(CSTRUnit):
    def __new__(cls,*a,**k): o=super().__new__(cls); o.count=0; return o
    def __init__(self,name,volume): super().__init__(name,m,volume,["in"],conditions=dict(T))
def fac(name,volume): return CSTRUnit(name,m,volume,["in"],conditions=dict(T))
C={"extra arguments":(lambda v:Extra("u",v,leak=1.,tags=[1]),"volume",500.,800.),"same names, some missing (litres)":(lambda v:Litres("u",m,v*1000,["in"]),"volume",500.,800.),"same names (litres)":(lambda v:Same(name="u",model=m,volume=v*1000,input_port_names=["in"],conditions=dict(T)),"volume",500.,800.),
"*args, **kwargs":(lambda v:Star("u",m,v,["in"],conditions=dict(T)),"volume",500.,800.),"InitVar":(lambda v:IV("u",m,1.,["in"],conditions=dict(T),hrt=v/1000),"volume",500.,800.),"a public field worked out":(lambda v:Fld("u",m,v,["in"],conditions=dict(T)),"volume",500.,800.),"field(init=False)":(lambda v:NoInitF("u",m,v,["in"],conditions=dict(T)),"volume",500.,800.),
"keeps a private value":(lambda v:Kept("u",v),"volume",500.,800.),"MBR":(lambda v:Mbr("u",v),"volume",500.,800.),"Takacs":(lambda v:Tak("u",v),"area",500.,800.),"storage":(lambda v:Sto("u",v),"volume",500.,800.),"primary":(lambda v:Pi("u",v),"volume",500.,800.),"own __new__":(lambda v:New("u",v),"volume",500.,800.)}
def plant(u,ck="d"):
    p=Plant("p",time_unit=ck); p.add_unit(u); p.add_influent("f",InfluentSeries.constant(m,Q=1000./(24 if ck=="h" else 1),SS=60.,XB_H=500.,XI=300.,SNH=25.,SALK=7.),to="u."+u.input_ports[0]); return p
te=lambda ck:jnp.array([0.,.02,.05])*(24 if ck=="h" else 1)
def num(p,ck):
    s=p.solve((0.,float(te(ck)[-1])),t_eval=te(ck)); return np.concatenate([np.asarray(s.state).ravel(),np.asarray(p.stream(s,"u."+p.units["u"].output_ports[0]).C).ravel()])
def tr(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: r=f()
        except Exception as e: r=f"{type(e).__name__}: {str(e)[:200]}"
    return r,[str(x.message)[:170] for x in w if "aquakin" in str(x.filename) or "keeps" in str(x.message) or "unit" in str(x.message)]
d=lambda a,b:a if isinstance(a,str) else b if isinstance(b,str) else f"{np.abs(a-b).max():.1e}"
HAS=hasattr(Plant,"compile")
for ck in ("d","h"):
  for n,(mk,at,a,b) in C.items():
    p=plant(mk(a),ck); l,_=tr(lambda:num(p,ck)); o=[]
    if HAS: c,w=tr(p.compile); k,_=tr(lambda:num(c,ck)) if not isinstance(c,str) else (c,0); o+=["compiled-live",d(l,k),w or ""]
    setattr(p.units["u"],at,b); r,_=tr(lambda:num(plant(mk(b),ck),ck)); l2,_=tr(lambda:num(p,ck)); o+=["| edited: live-right",d(l2,r)]
    if HAS: c2,w=tr(p.compile); k2,_=tr(lambda:num(c2,ck)) if not isinstance(c2,str) else (c2,0); o+=["compiled-right",d(k2,r),"old-compiled-kept",d(tr(lambda:num(c,ck))[0],k),"WARN "+w[0] if w else "", "edit matters",d(l,r)]
    print(ck,n,":",*o,flush=True)
