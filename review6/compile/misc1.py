"""Assorted edges of Plant.compile. Each prints what happens."""
import warnings; warnings.simplefilter("ignore")
import sys,copy,pickle,dataclasses; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/units")
from common import tiny, np, jnp, jax, aquakin
from aquakin.plant import *
from aquakin.plant.influent import InfluentSeries, InfluentExpression
from aquakin.plant.units import StatelessUnit
M=tiny()
def tank(n,V,ports=("in",),**k): return CSTRUnit(name=n,model=M,volume=V,input_port_names=list(ports),conditions={"T":293.15},**k)
def tr(name,f):
    try: print(f"{name}: {f()}",flush=True)
    except Exception as e: print(f"{name}: RAISES {type(e).__name__}: {str(e)[:230]}",flush=True)
def simple(clock="d",Q=10.):
    p=Plant("p",time_unit=clock); p.add_unit(tank("a",100.)); p.add_influent("f",M.influent({"A":100.},Q=Q),to="a.in"); return p
te=jnp.linspace(0,1.,3)
last=lambda p:np.asarray(p.solve((0.,1.),t_eval=te).state[-1])
# 1 deepcopy / pickle, before and after compile
p=simple(); last(p)
tr("deepcopy(plant) before compile",lambda:last(copy.deepcopy(p)))
s=p.solve((0.,1.),t_eval=te); tr("deepcopy(sol) before",lambda:type(copy.deepcopy(s)))
c=p.compile()
tr("deepcopy(plant) after compile",lambda:last(copy.deepcopy(p)))
sc=c.solve((0.,1.),t_eval=te)
tr("deepcopy(compiled)",lambda:last(copy.deepcopy(c)))
tr("deepcopy(sol of compiled)",lambda:type(copy.deepcopy(sc)))
tr("copy.copy(plant).compile() is same",lambda:copy.copy(p).compile() is c)
def cc():
    q=copy.copy(p); q.units=dict(p.units); q.recycle_tol=1e-3; return q.compile()._copied_from is q
tr("copied plant's compile knows its plant",cc)
tr("read sol through copy.copy plant",lambda:float(copy.copy(p).stream(sc,"a.out").Q[0]))
for nm,o in (("plant",p),("compiled",c)): tr("pickle "+nm,lambda:len(pickle.dumps(o)))
q0=simple(); tr("pickle fresh plant",lambda:len(pickle.dumps(q0)))
# 2 user array aliasing
for n in (3,4000):
    t=np.linspace(0,2,n); Q=np.full(n,10.); C=np.tile([100.,0,0,0,0],(n,1))
    p=Plant("p",time_unit="d"); p.add_unit(tank("a",100.)); p.add_influent("f",InfluentSeries(t=t,Q=Q,C=C,model=M),to="a.in")
    c=p.compile(); r0=last(c); Q[:]=40.; C[:,0]=5.
    print("user array reused, n",n,"compiled before/after",r0[0],last(c)[0],"live",last(p)[0])
# 3 custom dataclass unit with derived public attribute edited
@dataclasses.dataclass
class Gain(StatelessUnit):
    name:str; model:object; k0:float=2.
    def __post_init__(self): self.k=self.k0
    input_ports=property(lambda s:["in"]); output_ports=property(lambda s:["out"])
    def compute_outputs(self,t,state,inputs,params,signals=None):
        i=inputs["in"]; return {"out":i.with_C(i.C*self.k)}
    def flow_outputs(self,q,params,ctx=None): return {"out":q["in"]}
p=Plant("p",time_unit="d"); g=Gain("g",M); p.add_unit(g); p.add_unit(tank("a",100.)); p.connect("g","a"); p.add_influent("f",M.influent({"A":100.},Q=10.),to="g.in")
g.k=5.
tr("custom unit k edited 2->5: live A, compiled A",lambda:(last(p)[0],last(p.compile())[0]))
@dataclasses.dataclass
class Gain2(Gain):
    k:float=dataclasses.field(default=2.,init=False)
    def __post_init__(self): pass
p=Plant("p",time_unit="d"); g=Gain2("g",M); p.add_unit(g); p.add_unit(tank("a",100.)); p.connect("g","a"); p.add_influent("f",M.influent({"A":100.},Q=10.),to="g.in")
g.k=5.
tr("custom unit init=False field k edited 2->5: live A, compiled A",lambda:(last(p)[0],last(p.compile())[0]))
# 4 one unit on two plants with different clocks
u=tank("a",100.)
def on(cl):
    p=Plant(cl,time_unit=cl); p.add_unit(u); p.add_influent("f",M.influent({"A":100.},Q=10. if cl=="d" else 10/24),to="a.in"); return p
pd,ph=on("d"),on("h")
cd=pd.compile(); ch=ph.compile()
f=lambda x,T:np.asarray(x.solve((0.,T),t_eval=jnp.array([0.,T])).state[-1])[0]
print("two clocks compiled",f(cd,1.),f(ch,24.),f(cd,1.),"live",f(pd,1.),f(ph,24.),f(pd,1.), "compile after other:",f(pd.compile(),1.),pd.compile() is cd)
# 5 saved results
import tempfile,os
