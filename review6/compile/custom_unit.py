"""A user's own unit, a dataclass, on a compiled plant. Feed A=100 at 10 m3/d through the unit (multiplies C by its gain g) into a 100 m3 tank, k=2/d.
RIGHT: steady A = g*100*Q/(Q+kV) = g*1000/210 (closed form); the live plant gives it.
1. a public attribute made in __post_init__ and changed afterwards; 2. a list / dict / array setting that __post_init__ converts (percent to fraction)."""
import warnings; warnings.simplefilter("ignore")
import sys,dataclasses; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/units")
from common import tiny, np, jnp, jax, aquakin
from aquakin.plant import *
from aquakin.plant.units import StatelessUnit
print(aquakin.__file__); M=tiny()
class Base(StatelessUnit):
    input_ports=property(lambda s:["in"]); output_ports=property(lambda s:["out"])
    def compute_outputs(self,t,state,inputs,params,signals=None):
        i=inputs["in"]; return {"out":i.with_C(i.C*self.g())}
    def flow_outputs(self,q,params,ctx=None): return {"out":q["in"]}
@dataclasses.dataclass
class Attr(Base):
    name:str; model:object; percent:float=50.
    def __post_init__(self): self.fraction=self.percent/100
    def g(self): return self.fraction
@dataclasses.dataclass
class Dict(Base):
    name:str; model:object; percent:dict=None
    def __post_init__(self): self.percent={k:v/100 for k,v in self.percent.items()}
    def g(self): return self.percent["A"]
@dataclasses.dataclass
class Array(Base):
    name:str; model:object; percent:object=None
    def __post_init__(self): self.percent=np.asarray(self.percent)/100
    def g(self): return jnp.asarray(self.percent)
@dataclasses.dataclass
class Scalar(Base):
    name:str; model:object; percent:float=50.
    def __post_init__(self): self.percent=self.percent/100
    def g(self): return self.percent
def run(u,g,edit=None):
    p=Plant("p",time_unit="d"); p.add_unit(u); p.add_unit(CSTRUnit(name="a",model=M,volume=100.,input_port_names=["in"],conditions={"T":293.15})); p.connect("g","a"); p.add_influent("f",M.influent({"A":100.},Q=10.),to="g.in")
    if edit: edit(u)
    r=[f"RIGHT {g*1000/210:.5f}"]
    for nm,f in(("live",lambda:p),("compiled",p.compile)):
        try: r.append(f"{nm} {float(f().steady_state().state[0]):.5f}")
        except Exception as e: r.append(f"{nm} {type(e).__name__}: {str(e)[:120]}")
    print(type(u).__name__,*r,sep=" | ")
run(Attr("g",M),.5); run(Attr("g",M),.8,lambda u:setattr(u,"fraction",.8))
run(Dict("g",M,{"A":50.}),.5); run(Array("g",M,[50.]*5),.5); run(Scalar("g",M),.5)
